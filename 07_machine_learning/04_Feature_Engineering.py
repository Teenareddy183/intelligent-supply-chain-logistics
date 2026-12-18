# Databricks notebook source
from pyspark.sql import functions as F

CATALOG = "logistics_catalog"

df = spark.table(
    f"{CATALOG}.ml.shipment_training_dataset"
)

print("Total records:", df.count())
print("Total columns:", len(df.columns))

# COMMAND ----------

feature_df = (
    df
    .withColumn(
        "shipment_month",
        F.month("shipment_date")
    )
    .withColumn(
        "shipment_day_of_week",
        F.dayofweek("shipment_date")
    )
    .withColumn(
        "is_weekend",
        F.when(
            F.dayofweek("shipment_date").isin(1, 7),
            1
        ).otherwise(0)
    )
)

display(
    feature_df.select(
        "shipment_date",
        "shipment_month",
        "shipment_day_of_week",
        "is_weekend"
    ).limit(10)
)

# COMMAND ----------

feature_df = (
    feature_df
    .withColumn(
        "order_processing_days",
        F.datediff("shipment_date", "order_date")
    )
    .withColumn(
        "planned_delivery_days",
        F.datediff(
            "expected_delivery_date",
            "shipment_date"
        )
    )
    .withColumn(
        "required_delivery_days",
        F.datediff(
            "required_delivery_date",
            "shipment_date"
        )
    )
    .withColumn(
        "delivery_schedule_slack",
        F.datediff(
            "required_delivery_date",
            "expected_delivery_date"
        )
    )
)

display(
    feature_df.select(
        "order_processing_days",
        "planned_delivery_days",
        "required_delivery_days",
        "delivery_schedule_slack"
    ).limit(10)
)

# COMMAND ----------

feature_df = (
    feature_df
    .withColumn(
        "required_avg_speed_kmph",
        F.when(
            F.col("estimated_transit_hours") > 0,
            F.col("distance_km") /
            F.col("estimated_transit_hours")
        ).otherwise(None)
    )
    .withColumn(
        "same_city_delivery",
        F.when(
            F.col("origin_city") ==
            F.col("destination_city"), 1
        ).otherwise(0)
    )
    .withColumn(
        "same_region_delivery",
        F.when(
            F.col("origin_region") ==
            F.col("destination_region"), 1
        ).otherwise(0)
    )
)

display(
    feature_df.select(
        "distance_km",
        "estimated_transit_hours",
        "required_avg_speed_kmph",
        "same_city_delivery",
        "same_region_delivery"
    ).limit(10)
)

# COMMAND ----------

feature_df = (
    feature_df
    .withColumn(
        "supplier_contract_age_days",
        F.datediff(
            "shipment_date",
            "contract_start_date"
        )
    )
    .withColumn(
        "supplier_contract_remaining_days",
        F.datediff(
            "contract_end_date",
            "shipment_date"
        )
    )
    .withColumn(
        "carrier_region_match",
        F.when(
            F.col("origin_region") ==
            F.col("carrier_service_region"), 1
        ).otherwise(0)
    )
)

display(
    feature_df.select(
        "supplier_contract_age_days",
        "supplier_contract_remaining_days",
        "carrier_region_match"
    ).limit(10)
)

# COMMAND ----------

engineered_columns = [
    "shipment_month",
    "shipment_day_of_week",
    "is_weekend",
    "order_processing_days",
    "planned_delivery_days",
    "required_delivery_days",
    "delivery_schedule_slack",
    "required_avg_speed_kmph",
    "same_city_delivery",
    "same_region_delivery",
    "supplier_contract_age_days",
    "supplier_contract_remaining_days",
    "carrier_region_match"
]

display(
    feature_df.select(
        *engineered_columns
    ).summary()
)

# COMMAND ----------

display(
    feature_df.agg(
        F.count("*").alias("total_records"),

        F.countDistinct("shipment_id")
        .alias("unique_shipments"),

        F.sum(
            F.when(
                F.col("order_processing_days") < 0,
                1
            ).otherwise(0)
        ).alias("invalid_processing_days"),

        F.sum(
            F.when(
                F.col("planned_delivery_days") < 0,
                1
            ).otherwise(0)
        ).alias("invalid_planned_days"),

        F.sum(
            F.when(
                F.col("supplier_contract_age_days") < 0,
                1
            ).otherwise(0)
        ).alias("contract_not_started"),

        F.sum(
            F.when(
                F.col("supplier_contract_remaining_days") < 0,
                1
            ).otherwise(0)
        ).alias("contract_expired"),

        F.sum(
            F.when(
                F.col("estimated_transit_hours") <= 0,
                1
            ).otherwise(0)
        ).alias("invalid_transit_hours")
    )
)

# COMMAND ----------

print("Original columns:", len(df.columns))

print("New engineered features:",
      len(engineered_columns))

print("Total columns:", len(feature_df.columns))

print("Total records:", feature_df.count())

# COMMAND ----------

display(
    feature_df.filter(
        F.col("order_processing_days") > 7
    ).select(
        "shipment_id",
        "order_id",
        "order_date",
        "shipment_date",
        "order_processing_days",
        "is_delayed"
    ).orderBy(
        F.desc("order_processing_days")
    )
)

print(
    "Orders taking more than 7 days:",
    feature_df.filter(
        F.col("order_processing_days") > 7
    ).count()
)

# COMMAND ----------

validation = feature_df.agg(
    F.sum(
        F.when(
            F.col("supplier_contract_remaining_days") < 0,
            1
        ).otherwise(0)
    ).alias("expired_contracts"),

    F.sum(
        F.when(
            F.col("estimated_transit_hours") <= 0,
            1
        ).otherwise(0)
    ).alias("invalid_transit_hours"),

    F.sum(
        F.when(
            F.col("required_avg_speed_kmph").isNull(),
            1
        ).otherwise(0)
    ).alias("missing_required_speed"),

    F.sum(
        F.when(
            F.col("planned_delivery_days") == 0,
            1
        ).otherwise(0)
    ).alias("same_day_planned_deliveries")
)

display(validation)

# COMMAND ----------

print("Origin regions:")

display(
    feature_df.select("origin_region").distinct()
)

print("Carrier service regions:")

display(
    feature_df.select(
        "carrier_service_region"
    ).distinct()
)

display(
    feature_df.groupBy("carrier_region_match")
    .count()
)

# COMMAND ----------

missing_features = []

for column in engineered_columns:

    missing_count = feature_df.filter(
        F.col(column).isNull()
    ).count()

    missing_features.append(
        (column, missing_count)
    )

display(
    spark.createDataFrame(
        missing_features,
        ["feature_name", "missing_count"]
    )
)

# COMMAND ----------

feature_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(
        "logistics_catalog.ml.shipment_engineered_features"
    )

print("Engineered feature dataset saved successfully")

# COMMAND ----------

engineered_df = spark.table(
    "logistics_catalog.ml.shipment_engineered_features"
)

print("Total records:", engineered_df.count())
print("Total columns:", len(engineered_df.columns))

display(
    spark.sql(
        "SHOW TABLES IN logistics_catalog.ml"
    )
)

# COMMAND ----------

