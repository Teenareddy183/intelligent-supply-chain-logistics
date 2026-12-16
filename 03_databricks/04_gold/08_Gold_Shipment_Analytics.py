# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql.window import Window

catalog = "logistics_catalog"

silver = f"{catalog}.silver"
gold = f"{catalog}.gold"
quality = f"{catalog}.quality"

print("Gold layer configuration completed.")

# COMMAND ----------

shipments = spark.table(f"{silver}.shipments")
orders = spark.table(f"{silver}.orders")
suppliers = spark.table(f"{silver}.suppliers")
warehouses = spark.table(f"{silver}.warehouses")
carriers = spark.table(f"{silver}.carriers")
vehicles = spark.table(f"{silver}.vehicles")
events = spark.table(f"{silver}.vehicle_events")
costs = spark.table(f"{silver}.transport_costs")

print("Required Silver tables loaded successfully.")

# COMMAND ----------

display(
    spark.table(
        f"{quality}.silver_overall_quality_metrics"
    )
)

display(
    spark.table(
        f"{quality}.silver_complete_cleaning_summary"
    ).select(
        "table_name",
        "bronze_records",
        "duplicates_removed",
        "rejected_records",
        "silver_records",
        "reconciliation_status"
    )
)

# COMMAND ----------

def save_gold_table(df, table_name):

    (
        df.withColumn(
            "_gold_processed_timestamp",
            F.current_timestamp()
        )
        .write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(f"{gold}.{table_name}")
    )

    print(f"Gold table created: {table_name}")
    print(f"Total records: {df.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC Identify the latest event for each shipment

# COMMAND ----------

event_window = Window.partitionBy(
    "shipment_id"
).orderBy(
    F.col("event_timestamp").desc_nulls_last(),
    F.col("event_id").desc()
)

latest_events = (
    events
    .withColumn(
        "row_number",
        F.row_number().over(event_window)
    )
    .filter(F.col("row_number") == 1)
    .select(
        "shipment_id",
        F.col("event_type").alias("latest_event_type"),
        F.col("event_timestamp").alias("latest_event_timestamp"),
        F.col("location").alias("latest_location"),
        F.col("event_status").alias("latest_event_status")
    )
)

display(latest_events.limit(10))

# COMMAND ----------

shipment_tracking = (
    shipments

    .join(
        suppliers.select(
            "supplier_id",
            "supplier_name"
        ),
        "supplier_id",
        "left"
    )

    .join(
        warehouses.select(
            "warehouse_id",
            "warehouse_name"
        ),
        "warehouse_id",
        "left"
    )

    .join(
        carriers.select(
            "carrier_id",
            "carrier_name"
        ),
        "carrier_id",
        "left"
    )

    .join(
        vehicles.select(
            "vehicle_id",
            "vehicle_number"
        ),
        "vehicle_id",
        "left"
    )

    .join(
        latest_events,
        "shipment_id",
        "left"
    )
)

display(shipment_tracking.limit(10))

# COMMAND ----------

# MAGIC %md Derive business-level shipment status

# COMMAND ----------

shipment_tracking = (
    shipment_tracking

    .withColumn(
        "delivery_performance_status",

        F.when(
            (F.col("shipment_status") == "Delivered") &
            (F.col("actual_delivery_date") >
             F.col("expected_delivery_date")),
            "Delayed Delivery"
        )

        .when(
            (F.col("shipment_status") == "Delivered") &
            (F.col("actual_delivery_date") <=
             F.col("expected_delivery_date")),
            "On-Time Delivery"
        )

        .when(
            (F.col("shipment_status") == "In Transit") &
            (F.current_date() >
             F.col("expected_delivery_date")),
            "Overdue"
        )

        .when(
            F.col("shipment_status") == "In Transit",
            "In Transit"
        )

        .otherwise(F.col("shipment_status"))
    )

    .withColumn(
        "tracking_availability",
        F.when(
            F.col("latest_event_timestamp").isNull(),
            "Missing Tracking Event"
        ).otherwise("Tracking Available")
    )

    .withColumn(
        "route",
        F.concat_ws(
            " → ",
            F.col("origin_city"),
            F.col("destination_city")
        )
    )
)

display(shipment_tracking.limit(10))

# COMMAND ----------

save_gold_table(
    shipment_tracking,
    "shipment_tracking"
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     delivery_performance_status,
# MAGIC     COUNT(*) AS total_shipments
# MAGIC FROM logistics_catalog.gold.shipment_tracking
# MAGIC GROUP BY delivery_performance_status
# MAGIC ORDER BY total_shipments DESC;

# COMMAND ----------

silver_count = shipments.count()

gold_count = spark.table(
    f"{gold}.shipment_tracking"
).count()

print("Silver shipment records:", silver_count)
print("Gold shipment records:", gold_count)

assert silver_count == gold_count, "Shipment count mismatch"

print("Shipment tracking validation: PASS")

# COMMAND ----------

# MAGIC %md 
# MAGIC Calculate overall delivery KPIs
# MAGIC

# COMMAND ----------

tracking = spark.table(f"{gold}.shipment_tracking")

delivery_performance = tracking.agg(

    F.count("*").alias("total_shipments"),

    F.count(
        F.when(
            F.col("shipment_status") == "Delivered", 1
        )
    ).alias("delivered_shipments"),

    F.count(
        F.when(
            F.col("delivery_performance_status") ==
            "On-Time Delivery", 1
        )
    ).alias("on_time_deliveries"),

    F.count(
        F.when(
            F.col("delivery_performance_status") ==
            "Delayed Delivery", 1
        )
    ).alias("delayed_deliveries"),

    F.count(
        F.when(
            F.col("delivery_performance_status") ==
            "Overdue", 1
        )
    ).alias("overdue_shipments"),

    F.count(
        F.when(
            F.col("shipment_status") == "In Transit", 1
        )
    ).alias("in_transit_shipments"),

    F.count(
        F.when(
            F.col("shipment_status") == "Failed", 1
        )
    ).alias("failed_shipments"),

    F.count(
        F.when(
            F.col("tracking_availability") ==
            "Missing Tracking Event", 1
        )
    ).alias("missing_tracking_shipments"),

    F.round(
        F.avg(
            F.when(
                F.col("shipment_status") == "Delivered",
                F.col("actual_transit_hours")
            )
        ), 2
    ).alias("avg_delivery_hours"),

    F.round(
        F.avg(
            F.when(
                F.col("delivery_performance_status") ==
                "Delayed Delivery",
                F.col("delay_hours")
            )
        ), 2
    ).alias("avg_delay_hours")
)

delivery_performance = (
    delivery_performance

    .withColumn(
        "on_time_delivery_percentage",
        F.round(
            F.expr(
                "try_divide(on_time_deliveries, delivered_shipments)"
            ) * 100, 2
        )
    )

    .withColumn(
        "delivery_success_percentage",
        F.round(
            F.expr(
                "try_divide(delivered_shipments, total_shipments)"
            ) * 100, 2
        )
    )

    .withColumn(
        "delay_percentage",
        F.round(
            F.expr(
                "try_divide(delayed_deliveries, delivered_shipments)"
            ) * 100, 2
        )
    )
)

display(delivery_performance)

save_gold_table(
    delivery_performance,
    "delivery_performance"
)

# COMMAND ----------

# MAGIC %md Analyze delays by route
# MAGIC

# COMMAND ----------

shipment_delay_analysis = (
    tracking

    .groupBy(
        "origin_city",
        "destination_city",
        "route"
    )

    .agg(
        F.count("*").alias("total_shipments"),

        F.count(
            F.when(
                F.col("shipment_status") == "Delivered", 1
            )
        ).alias("delivered_shipments"),

        F.count(
            F.when(
                F.col("delivery_performance_status") ==
                "Delayed Delivery", 1
            )
        ).alias("delayed_shipments"),

        F.count(
            F.when(
                F.col("delivery_performance_status") ==
                "Overdue", 1
            )
        ).alias("overdue_shipments"),

        F.round(
            F.avg(
                F.when(
                    F.col("delivery_performance_status") ==
                    "Delayed Delivery",
                    F.col("delay_hours")
                )
            ), 2
        ).alias("avg_delay_hours"),

        F.round(
            F.avg("distance_km"), 2
        ).alias("avg_distance_km")
    )

    .withColumn(
        "delay_percentage",
        F.round(
            F.expr(
                "try_divide(delayed_shipments, delivered_shipments)"
            ) * 100, 2
        )
    )
)

display(
    shipment_delay_analysis.orderBy(
        F.desc_nulls_last("delay_percentage")
    )
)

save_gold_table(
    shipment_delay_analysis,
    "shipment_delay_analysis"
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     route,
# MAGIC     total_shipments,
# MAGIC     delivered_shipments,
# MAGIC     delayed_shipments,
# MAGIC     delay_percentage,
# MAGIC     avg_delay_hours
# MAGIC FROM logistics_catalog.gold.shipment_delay_analysis
# MAGIC WHERE delivered_shipments >= 5
# MAGIC ORDER BY delay_percentage DESC
# MAGIC LIMIT 10;

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN logistics_catalog.gold;