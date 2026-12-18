# Databricks notebook source
display(spark.sql("SHOW CATALOGS"))

# COMMAND ----------

CATALOG = "logistics_catalog"

display(spark.sql(f"SHOW TABLES IN {CATALOG}.silver"))

# COMMAND ----------

shipments = spark.table(f"{CATALOG}.silver.shipments")

shipments.printSchema()

# COMMAND ----------

display(shipments.limit(10))

# COMMAND ----------

print("Total shipment records:", shipments.count())

# COMMAND ----------

from pyspark.sql import functions as F

CATALOG = "logistics_catalog"

shipments = spark.table(
    f"{CATALOG}.silver.shipments"
)

print("Total shipments:", shipments.count())

# COMMAND ----------

display(
    shipments.groupBy("shipment_status")
    .count()
    .orderBy(F.desc("count"))
)

# COMMAND ----------

display(
    shipments.groupBy("delivery_status")
    .count()
    .orderBy(F.desc("count"))
)

# COMMAND ----------

display(
    shipments.groupBy("is_delayed")
    .count()
    .withColumn(
        "percentage",
        F.round(F.col("count") / shipments.count() * 100, 2)
    )
    .orderBy("is_delayed")
)

# COMMAND ----------

historical_shipments = shipments.filter(
    (F.col("shipment_status") == "Delivered") &
    (F.col("is_delayed").isin(0, 1)) &
    (F.col("actual_delivery_date").isNotNull()) &
    (F.col("expected_delivery_date").isNotNull()) &
    (F.col("shipment_date").isNotNull())
)

print("Total shipments:", shipments.count())

print(
    "Eligible historical shipments:",
    historical_shipments.count()
)

print(
    "Excluded shipments:",
    shipments.count() - historical_shipments.count()
)

# COMMAND ----------

total_historical = historical_shipments.count()

display(
    historical_shipments.groupBy("is_delayed")
    .count()
    .withColumn(
        "percentage",
        F.round(
            F.col("count") / total_historical * 100, 2
        )
    )
)

# COMMAND ----------

display(
    historical_shipments.agg(
        F.count("*").alias("total_records"),

        F.sum(
            F.when(
                F.col("is_delayed") == 1, 1
            ).otherwise(0)
        ).alias("delayed_shipments"),

        F.sum(
            F.when(
                F.col("is_delayed") == 0, 1
            ).otherwise(0)
        ).alias("on_time_shipments"),

        F.sum(
            F.when(
                (F.col("is_delayed") == 1) &
                (F.col("delay_hours") <= 0),
                1
            ).otherwise(0)
        ).alias("invalid_delayed_labels"),

        F.sum(
            F.when(
                (F.col("is_delayed") == 0) &
                (F.col("delay_hours") > 0),
                1
            ).otherwise(0)
        ).alias("invalid_on_time_labels"),

        F.sum(
            F.when(
                F.col("delay_hours").isNull(), 1
            ).otherwise(0)
        ).alias("missing_delay_hours"),

        F.sum(
            F.when(
                F.col("actual_delivery_date") <
                F.col("shipment_date"), 1
            ).otherwise(0)
        ).alias("invalid_date_sequence")
    )
)

# COMMAND ----------

display(
    historical_shipments
    .withColumn(
        "date_based_delay",
        F.when(
            F.col("actual_delivery_date") >
            F.col("expected_delivery_date"), 1
        ).otherwise(0)
    )
    .groupBy("is_delayed", "date_based_delay")
    .count()
)

# COMMAND ----------

display(
    historical_shipments.select([
        F.count(
            F.when(F.col(c).isNull(), c)
        ).alias(c)
        for c in historical_shipments.columns
    ])
)

# COMMAND ----------

duplicates = (
    historical_shipments
    .groupBy("shipment_id")
    .count()
    .filter(F.col("count") > 1)
)

print("Duplicate shipment IDs:", duplicates.count())

display(duplicates)

# COMMAND ----------

display(
    historical_shipments.agg(
        F.min("shipment_date").alias("earliest_shipment"),
        F.max("shipment_date").alias("latest_shipment"),
        F.min("distance_km").alias("minimum_distance"),
        F.max("distance_km").alias("maximum_distance"),
        F.round(
            F.avg("distance_km"), 2
        ).alias("average_distance")
    )
)

# COMMAND ----------

supporting_tables = [
    "carriers",
    "suppliers",
    "vehicles",
    "warehouses",
    "orders",
    "order_items",
    "products",
    "vehicle_events",
    "transport_costs"
]

for table in supporting_tables:

    print("\n" + "=" * 60)
    print("TABLE:", table)
    print("=" * 60)

    df = spark.table(f"{CATALOG}.silver.{table}")

    print("Total records:", df.count())

    df.printSchema()

# COMMAND ----------

from pyspark.sql import functions as F

inconsistent_shipments = historical_shipments.filter(
    (F.col("is_delayed") == 0) &
    (F.col("delay_hours") > 0)
)

display(
    inconsistent_shipments.select(
        "shipment_id",
        "shipment_date",
        "expected_delivery_date",
        "actual_delivery_date",
        "estimated_transit_hours",
        "actual_transit_hours",
        "delay_hours",
        "is_delayed"
    )
)

# COMMAND ----------

display(
    historical_shipments
    .withColumn(
        "delay_from_transit",
        F.col("actual_transit_hours") -
        F.col("estimated_transit_hours")
    )
    .withColumn(
        "date_based_delay",
        F.when(
            F.col("actual_delivery_date") >
            F.col("expected_delivery_date"), 1
        ).otherwise(0)
    )
    .filter(
        (F.col("is_delayed") == 0) &
        (F.col("delay_hours") > 0)
    )
    .select(
        "shipment_id",
        "estimated_transit_hours",
        "actual_transit_hours",
        "delay_from_transit",
        "delay_hours",
        "date_based_delay",
        "is_delayed"
    )
)

# COMMAND ----------

clean_historical_shipments = historical_shipments.filter(
    (
        (F.col("is_delayed") == 0) &
        (F.col("delay_hours") == 0)
    ) |
    (
        (F.col("is_delayed") == 1) &
        (F.col("delay_hours") > 0)
    )
)

print(
    "Original historical records:",
    historical_shipments.count()
)

print(
    "Clean historical records:",
    clean_historical_shipments.count()
)

print(
    "Excluded inconsistent records:",
    historical_shipments.count() -
    clean_historical_shipments.count()
)

display(
    clean_historical_shipments
    .groupBy("is_delayed")
    .count()
)

# COMMAND ----------

