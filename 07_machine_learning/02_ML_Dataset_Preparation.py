# Databricks notebook source
from pyspark.sql import functions as F

CATALOG = "logistics_catalog"

shipments = spark.table(f"{CATALOG}.silver.shipments")

carriers = spark.table(f"{CATALOG}.silver.carriers")

suppliers = spark.table(f"{CATALOG}.silver.suppliers")

vehicles = spark.table(f"{CATALOG}.silver.vehicles")

warehouses = spark.table(f"{CATALOG}.silver.warehouses")

orders = spark.table(f"{CATALOG}.silver.orders")

order_items = spark.table(f"{CATALOG}.silver.order_items")

print("All required Silver tables loaded successfully")

# COMMAND ----------

historical_shipments = shipments.filter(
    (F.col("shipment_status") == "Delivered") &
    (F.col("is_delayed").isin(0, 1)) &
    (F.col("shipment_date").isNotNull()) &
    (F.col("actual_delivery_date").isNotNull()) &
    (F.col("expected_delivery_date").isNotNull()) &
    (
        (
            (F.col("is_delayed") == 0) &
            (F.col("delay_hours") == 0)
        ) |
        (
            (F.col("is_delayed") == 1) &
            (F.col("delay_hours") > 0)
        )
    )
)

print("Historical training records:",
      historical_shipments.count())

# COMMAND ----------

shipment_features = historical_shipments.select(
    "shipment_id",
    "supplier_id",
    "vehicle_id",
    "carrier_id",
    "warehouse_id",
    "order_id",
    "shipment_date",
    "expected_delivery_date",
    "actual_delivery_date",
    "origin_city",
    "destination_city",
    "origin_region",
    "destination_region",
    "distance_km",
    "estimated_transit_hours",
    "delivery_type",
    "shipping_priority",
    "is_delayed"
)

display(shipment_features.limit(5))

# COMMAND ----------

carrier_features = carriers.select(
    "carrier_id",
    "carrier_type",
    F.col("service_region").alias(
        "carrier_service_region"
    )
)

display(carrier_features.limit(5))

# COMMAND ----------

supplier_features = suppliers.select(
    "supplier_id",
    "supplier_type",
    F.col("region").alias("supplier_region"),
    "contract_start_date",
    "contract_end_date"
)

display(supplier_features.limit(5))

# COMMAND ----------

vehicle_features = vehicles.select(
    "vehicle_id",
    "vehicle_type",
    "fuel_type",
    "capacity_kg"
)

display(vehicle_features.limit(5))

# COMMAND ----------

warehouse_features = warehouses.select(
    "warehouse_id",
    F.col("storage_capacity").alias(
        "warehouse_capacity"
    )
)

display(warehouse_features.limit(5))


# COMMAND ----------

order_features = orders.select(
    "order_id",
    "order_date",
    "required_delivery_date",
    "order_priority",
    F.col("total_order_value").cast("double")
)

display(order_features.limit(5))

# COMMAND ----------

order_item_features = (
    order_items
    .groupBy("order_id")
    .agg(
        F.sum("quantity").alias(
            "total_order_quantity"
        ),

        F.countDistinct("product_id").alias(
            "unique_products"
        ),

        F.count("order_item_id").alias(
            "total_order_items"
        ),

        F.countDistinct("supplier_id").alias(
            "order_supplier_count"
        )
    )
)

display(order_item_features.limit(5))

print(
    "Aggregated order records:",
    order_item_features.count()
)

# COMMAND ----------

join_tables = [
    ("carriers", carrier_features, "carrier_id"),
    ("suppliers", supplier_features, "supplier_id"),
    ("vehicles", vehicle_features, "vehicle_id"),
    ("warehouses", warehouse_features, "warehouse_id"),
    ("orders", order_features, "order_id"),
    ("order_items", order_item_features, "order_id")
]

for name, df, key in join_tables:

    duplicate_count = (
        df.groupBy(key)
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    print(
        name,
        "| Duplicate join keys:",
        duplicate_count
    )

    assert duplicate_count == 0, (
        f"Duplicate keys found in {name}"
    )

# COMMAND ----------

ml_dataset = (
    shipment_features

    .join(
        carrier_features,
        on="carrier_id",
        how="left"
    )

    .join(
        supplier_features,
        on="supplier_id",
        how="left"
    )

    .join(
        vehicle_features,
        on="vehicle_id",
        how="left"
    )

    .join(
        warehouse_features,
        on="warehouse_id",
        how="left"
    )

    .join(
        order_features,
        on="order_id",
        how="left"
    )

    .join(
        order_item_features,
        on="order_id",
        how="left"
    )
)

print(
    "Before joining:",
    shipment_features.count()
)

print(
    "After joining:",
    ml_dataset.count()
)

print(
    "Total columns:",
    len(ml_dataset.columns)
)

display(ml_dataset.limit(10))

# COMMAND ----------

display(
    ml_dataset.agg(
        F.count("*").alias("total_records"),

        F.countDistinct("shipment_id").alias(
            "unique_shipments"
        ),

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
                F.col("order_date") >
                F.col("shipment_date"), 1
            ).otherwise(0)
        ).alias("invalid_order_date"),

        F.sum(
            F.when(
                F.col("order_date").isNull(), 1
            ).otherwise(0)
        ).alias("missing_order_date"),

        F.sum(
            F.when(
                F.col("expected_delivery_date") <
                F.col("shipment_date"), 1
            ).otherwise(0)
        ).alias("invalid_expected_delivery_date")
    )
)

# COMMAND ----------

missing_values = ml_dataset.select([
    F.sum(
        F.when(
            F.col(c).isNull(), 1
        ).otherwise(0)
    ).alias(c)
    for c in ml_dataset.columns
])

display(missing_values)

# COMMAND ----------

ml_dataset.printSchema()

# COMMAND ----------

invalid_orders = ml_dataset.filter(
    F.col("order_date") > F.col("shipment_date")
)

display(
    invalid_orders.select(
        "shipment_id",
        "order_id",
        "order_date",
        "shipment_date",
        "expected_delivery_date",
        "is_delayed"
    )
)

print("Invalid order records:", invalid_orders.count())

# COMMAND ----------

ml_dataset_clean = ml_dataset.filter(
    (F.col("order_date") <= F.col("shipment_date")) &
    (F.col("expected_delivery_date") >= F.col("shipment_date")) &
    (F.col("actual_delivery_date") >= F.col("shipment_date"))
)

print("Records before cleaning:", ml_dataset.count())

print("Records after cleaning:", ml_dataset_clean.count())

print(
    "Removed records:",
    ml_dataset.count() - ml_dataset_clean.count()
)

# COMMAND ----------

missing_summary = ml_dataset_clean.select([
    F.sum(
        F.when(F.col(c).isNull(), 1).otherwise(0)
    ).alias(c)
    for c in ml_dataset_clean.columns
]).first().asDict()

missing_df = spark.createDataFrame(
    [
        (column, int(count))
        for column, count in missing_summary.items()
    ],
    ["column_name", "missing_count"]
)

display(
    missing_df.orderBy(F.desc("missing_count"))
)

# COMMAND ----------

display(
    ml_dataset_clean.agg(
        F.count("*").alias("total_records"),

        F.countDistinct("shipment_id").alias(
            "unique_shipments"
        ),

        F.sum(
            F.when(F.col("is_delayed") == 1, 1)
            .otherwise(0)
        ).alias("delayed_shipments"),

        F.sum(
            F.when(F.col("is_delayed") == 0, 1)
            .otherwise(0)
        ).alias("on_time_shipments"),

        F.sum(
            F.when(
                F.col("order_date") >
                F.col("shipment_date"), 1
            ).otherwise(0)
        ).alias("invalid_order_dates")
    )
)

# COMMAND ----------

spark.sql("""
CREATE SCHEMA IF NOT EXISTS logistics_catalog.ml
""")

display(
    spark.sql("SHOW SCHEMAS IN logistics_catalog")
)

# COMMAND ----------

ml_dataset_clean.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(
        "logistics_catalog.ml.shipment_training_dataset"
    )

print("ML training dataset saved successfully")

# COMMAND ----------

display(
    spark.sql("SHOW TABLES IN logistics_catalog.ml")
)

# COMMAND ----------

training_df = spark.table(
    "logistics_catalog.ml.shipment_training_dataset"
)

print("Total records:", training_df.count())

print("Total columns:", len(training_df.columns))

display(training_df.limit(10))

# COMMAND ----------

order_item_columns = [
    "total_order_quantity",
    "unique_products",
    "total_order_items",
    "order_supplier_count"
]

display(
    ml_dataset_clean.filter(
        F.col("total_order_quantity").isNull()
    ).select(
        "shipment_id",
        "order_id",
        "total_order_value",
        *order_item_columns,
        "is_delayed"
    )
)

# COMMAND ----------

from functools import reduce

missing_condition = reduce(
    lambda a, b: a | b,
    [F.col(c).isNull() for c in order_item_columns]
)

ml_dataset_final = ml_dataset_clean.withColumn(
    "order_items_missing",
    F.when(missing_condition, 1).otherwise(0)
)

display(
    ml_dataset_final
    .groupBy("order_items_missing")
    .count()
)

# COMMAND ----------

spark.sql("""
CREATE SCHEMA IF NOT EXISTS logistics_catalog.ml
""")

ml_dataset_final.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(
        "logistics_catalog.ml.shipment_training_dataset"
    )

print("Final ML training dataset saved successfully")

# COMMAND ----------

training_df = spark.table(
    "logistics_catalog.ml.shipment_training_dataset"
)

print("Total records:", training_df.count())
print("Total columns:", len(training_df.columns))

display(training_df.limit(5))