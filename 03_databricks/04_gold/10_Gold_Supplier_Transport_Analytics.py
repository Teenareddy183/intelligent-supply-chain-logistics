# Databricks notebook source
from pyspark.sql import functions as F

catalog = "logistics_catalog"

silver = f"{catalog}.silver"
gold = f"{catalog}.gold"
quality = f"{catalog}.quality"

# COMMAND ----------

suppliers = spark.table(f"{silver}.suppliers")
carriers = spark.table(f"{silver}.carriers")
vehicles = spark.table(f"{silver}.vehicles")
costs = spark.table(f"{silver}.transport_costs")
events = spark.table(f"{silver}.vehicle_events")
tracking = spark.table(f"{gold}.shipment_tracking")

print("Required tables loaded successfully.")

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

# MAGIC %md supplier shipment metrics
# MAGIC

# COMMAND ----------

supplier_metrics = (
    tracking.groupBy("supplier_id")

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
                "On-Time Delivery", 1
            )
        ).alias("on_time_shipments"),

        F.count(
            F.when(
                F.col("delivery_performance_status") ==
                "Delayed Delivery", 1
            )
        ).alias("delayed_shipments"),

        F.count(
            F.when(
                F.col("shipment_status") == "Failed", 1
            )
        ).alias("failed_shipments"),

        F.count(
            F.when(
                F.col("shipment_status") == "Returned", 1
            )
        ).alias("returned_shipments"),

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
)

display(supplier_metrics)

# COMMAND ----------

supplier_scorecard = (
    suppliers.select(
        "supplier_id",
        "supplier_name",
        "supplier_type",
        "city",
        "region",
        "supplier_rating",
        "contract_start_date",
        "contract_end_date",
        "supplier_status"
    )

    .join(
        supplier_metrics,
        "supplier_id",
        "left"
    )

    .fillna(0, subset=[
        "total_shipments",
        "delivered_shipments",
        "on_time_shipments",
        "delayed_shipments",
        "failed_shipments",
        "returned_shipments"
    ])

    .withColumn(
        "on_time_delivery_percentage",
        F.round(
            F.expr(
                "try_divide(on_time_shipments, delivered_shipments)"
            ) * 100, 2
        )
    )

    .withColumn(
        "delay_percentage",
        F.round(
            F.expr(
                "try_divide(delayed_shipments, delivered_shipments)"
            ) * 100, 2
        )
    )

    .withColumn(
        "contract_status",

        F.when(
            F.col("contract_end_date").isNull() |
            F.col("contract_start_date").isNull(),
            "Unknown"
        )

        .when(
            F.col("contract_end_date") < F.current_date(),
            "Expired"
        )

        .when(
            F.col("contract_start_date") > F.current_date(),
            "Not Started"
        )

        .when(
            F.datediff(
                F.col("contract_end_date"),
                F.current_date()
            ) <= 30,
            "Expiring Soon"
        )

        .otherwise("Valid")
    )
)

display(supplier_scorecard)

# COMMAND ----------

supplier_scorecard = (
    supplier_scorecard

    .withColumn(
        "performance_category",

        F.when(
            F.col("delivered_shipments") < 5,
            "Insufficient Data"
        )

        .when(
            F.col("on_time_delivery_percentage") >= 95,
            "Excellent"
        )

        .when(
            F.col("on_time_delivery_percentage") >= 85,
            "Good"
        )

        .when(
            F.col("on_time_delivery_percentage") >= 70,
            "Average"
        )

        .otherwise("Poor")
    )

    .withColumn(
        "supplier_risk_level",

        F.when(
            F.col("contract_status") == "Expired",
            "High"
        )

        .when(
            F.col("performance_category") == "Poor",
            "High"
        )

        .when(
            F.col("contract_status").isin(
                "Expiring Soon", "Not Started"
            ) |
            (F.col("performance_category") == "Average"),
            "Medium"
        )

        .when(
            F.col("performance_category") ==
            "Insufficient Data",
            "Unknown"
        )

        .when(
            F.col("contract_status") == "Unknown",
            "Unknown"
        )

        .otherwise("Low")
    )
)

display(supplier_scorecard)

# COMMAND ----------

save_gold_table(
    supplier_scorecard,
    "supplier_scorecard"
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     supplier_id,
# MAGIC     supplier_name,
# MAGIC     supplier_rating,
# MAGIC     total_shipments,
# MAGIC     on_time_delivery_percentage,
# MAGIC     delay_percentage,
# MAGIC     contract_status,
# MAGIC     performance_category,
# MAGIC     supplier_risk_level
# MAGIC FROM logistics_catalog.gold.supplier_scorecard
# MAGIC WHERE supplier_risk_level = 'High'
# MAGIC ORDER BY delay_percentage DESC;

# COMMAND ----------

# MAGIC %md Transport cost analysis
# MAGIC

# COMMAND ----------

transport_details = (
    costs

    .join(
        tracking.select(
            "shipment_id",
            "origin_city",
            "destination_city",
            "route",
            "shipment_status",
            "delivery_performance_status"
        ),
        "shipment_id",
        "left"
    )

    .join(
        carriers.select(
            "carrier_id",
            "carrier_name",
            "carrier_type"
        ),
        "carrier_id",
        "left"
    )

    .withColumn(
        "cost_month",
        F.trunc("cost_recorded_date", "month")
    )
)

display(transport_details.limit(10))

# COMMAND ----------

transport_cost_analysis = (
    transport_details

    .groupBy(
        "cost_month",
        "carrier_id",
        "carrier_name",
        "carrier_type",
        "origin_city",
        "destination_city",
        "route"
    )

    .agg(
        F.countDistinct("shipment_id").alias(
            "total_shipments"
        ),

        F.round(
            F.sum("distance_km"), 2
        ).alias("total_distance_km"),

        F.round(
            F.sum("fuel_cost"), 2
        ).alias("total_fuel_cost"),

        F.round(
            F.sum("toll_cost"), 2
        ).alias("total_toll_cost"),

        F.round(
            F.sum("labor_cost"), 2
        ).alias("total_labor_cost"),

        F.round(
            F.sum("handling_cost"), 2
        ).alias("total_handling_cost"),

        F.round(
            F.sum("additional_cost"), 2
        ).alias("total_additional_cost"),

        F.round(
            F.sum("total_transport_cost"), 2
        ).alias("total_transport_cost")
    )

    .withColumn(
        "avg_cost_per_shipment",
        F.round(
            F.expr(
                "try_divide(total_transport_cost, total_shipments)"
            ), 2
        )
    )

    .withColumn(
        "cost_per_km",
        F.round(
            F.expr(
                "try_divide(total_transport_cost, total_distance_km)"
            ), 2
        )
    )

    .withColumn(
        "fuel_cost_percentage",
        F.round(
            F.expr(
                "try_divide(total_fuel_cost, total_transport_cost)"
            ) * 100, 2
        )
    )
)

display(transport_cost_analysis)

# COMMAND ----------

save_gold_table(
    transport_cost_analysis,
    "transport_cost_analysis"
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     cost_month,
# MAGIC     ROUND(SUM(total_transport_cost), 2)
# MAGIC         AS total_transport_cost,
# MAGIC     ROUND(SUM(total_fuel_cost), 2)
# MAGIC         AS fuel_cost,
# MAGIC     ROUND(SUM(total_toll_cost), 2)
# MAGIC         AS toll_cost,
# MAGIC     ROUND(SUM(total_labor_cost), 2)
# MAGIC         AS labor_cost,
# MAGIC     ROUND(SUM(total_handling_cost), 2)
# MAGIC         AS handling_cost,
# MAGIC     ROUND(SUM(total_additional_cost), 2)
# MAGIC         AS additional_cost
# MAGIC FROM logistics_catalog.gold.transport_cost_analysis
# MAGIC GROUP BY cost_month
# MAGIC ORDER BY cost_month;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     route,
# MAGIC     SUM(total_shipments) AS shipment_count,
# MAGIC     ROUND(SUM(total_transport_cost), 2)
# MAGIC         AS total_cost,
# MAGIC     ROUND(
# MAGIC         TRY_DIVIDE(
# MAGIC             SUM(total_transport_cost),
# MAGIC             SUM(total_distance_km)
# MAGIC         ), 2
# MAGIC     ) AS cost_per_km
# MAGIC FROM logistics_catalog.gold.transport_cost_analysis
# MAGIC GROUP BY route
# MAGIC HAVING SUM(total_shipments) >= 5
# MAGIC ORDER BY cost_per_km DESC
# MAGIC LIMIT 10;

# COMMAND ----------

# MAGIC %md Carrier performance
# MAGIC

# COMMAND ----------

carrier_delivery = (
    tracking.groupBy("carrier_id")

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
                "On-Time Delivery", 1
            )
        ).alias("on_time_shipments"),

        F.count(
            F.when(
                F.col("delivery_performance_status") ==
                "Delayed Delivery", 1
            )
        ).alias("delayed_shipments"),

        F.count(
            F.when(
                F.col("shipment_status") == "Failed", 1
            )
        ).alias("failed_shipments"),

        F.round(
            F.avg(
                F.when(
                    F.col("shipment_status") == "Delivered",
                    F.col("actual_transit_hours")
                )
            ), 2
        ).alias("avg_delivery_hours")
    )
)

display(carrier_delivery)

# COMMAND ----------

carrier_costs = (
    costs.groupBy("carrier_id")

    .agg(
        F.countDistinct("shipment_id").alias(
            "shipments_with_cost_records"
        ),

        F.round(
            F.sum("total_transport_cost"), 2
        ).alias("total_transport_cost"),

        F.round(
            F.sum("distance_km"), 2
        ).alias("total_distance_km")
    )

    .withColumn(
        "cost_per_km",
        F.round(
            F.expr(
                "try_divide(total_transport_cost, total_distance_km)"
            ), 2
        )
    )

    .withColumn(
        "avg_cost_per_shipment",
        F.round(
            F.expr(
                """try_divide(
                    total_transport_cost,
                    shipments_with_cost_records
                )"""
            ), 2
        )
    )
)

display(carrier_costs)

# COMMAND ----------

carrier_costs = (
    costs.groupBy("carrier_id")

    .agg(
        F.countDistinct("shipment_id").alias(
            "shipments_with_cost_records"
        ),

        F.round(
            F.sum("total_transport_cost"), 2
        ).alias("total_transport_cost"),

        F.round(
            F.sum("distance_km"), 2
        ).alias("total_distance_km")
    )

    .withColumn(
        "cost_per_km",
        F.round(
            F.expr(
                "try_divide(total_transport_cost, total_distance_km)"
            ), 2
        )
    )

    .withColumn(
        "avg_cost_per_shipment",
        F.round(
            F.expr(
                """try_divide(
                    total_transport_cost,
                    shipments_with_cost_records
                )"""
            ), 2
        )
    )
)

display(carrier_costs)

# COMMAND ----------

carrier_performance = (
    carriers.select(
        "carrier_id",
        "carrier_name",
        "carrier_type",
        "service_region",
        "service_rating",
        "average_delivery_days",
        "carrier_status"
    )

    .join(
        carrier_delivery,
        "carrier_id",
        "left"
    )

    .join(
        carrier_costs,
        "carrier_id",
        "left"
    )

    .fillna(0, subset=[
        "total_shipments",
        "delivered_shipments",
        "on_time_shipments",
        "delayed_shipments",
        "failed_shipments",
        "shipments_with_cost_records"
    ])

    .withColumn(
        "on_time_delivery_percentage",
        F.round(
            F.expr(
                "try_divide(on_time_shipments, delivered_shipments)"
            ) * 100, 2
        )
    )

    .withColumn(
        "delay_percentage",
        F.round(
            F.expr(
                "try_divide(delayed_shipments, delivered_shipments)"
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
)

display(carrier_performance)

# COMMAND ----------

save_gold_table(
    carrier_performance,
    "carrier_performance"
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     carrier_name,
# MAGIC     carrier_type,
# MAGIC     service_rating,
# MAGIC     total_shipments,
# MAGIC     on_time_delivery_percentage,
# MAGIC     delay_percentage,
# MAGIC     avg_delivery_hours,
# MAGIC     cost_per_km,
# MAGIC     avg_cost_per_shipment
# MAGIC FROM logistics_catalog.gold.carrier_performance
# MAGIC WHERE delivered_shipments >= 5
# MAGIC ORDER BY on_time_delivery_percentage DESC;

# COMMAND ----------

# MAGIC %md Vehicle performance

# COMMAND ----------

vehicle_shipments = (
    tracking.groupBy("vehicle_id")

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

        F.round(
            F.sum("distance_km"), 2
        ).alias("total_shipment_distance_km")
    )
)

display(vehicle_shipments.limit(10))

# COMMAND ----------

vehicle_events = (
    events.groupBy("vehicle_id")

    .agg(
        F.count("*").alias("total_tracking_events"),

        F.count(
            F.when(
                F.col("event_type") == "VEHICLE_BREAKDOWN",
                1
            )
        ).alias("breakdown_events"),

        F.count(
            F.when(
                F.col("event_type") == "DELAY_REPORTED",
                1
            )
        ).alias("delay_events"),

        F.count(
            F.when(
                F.col("event_status") == "Exception",
                1
            )
        ).alias("exception_events"),

        F.countDistinct(
            F.when(
                F.col("event_type") == "VEHICLE_BREAKDOWN",
                F.col("shipment_id")
            )
        ).alias("shipments_with_breakdown"),

        F.max("event_timestamp").alias(
            "latest_event_timestamp"
        )
    )
)

display(vehicle_events.limit(10))

# COMMAND ----------

vehicle_costs = (
    costs.groupBy("vehicle_id")

    .agg(
        F.round(
            F.sum("total_transport_cost"), 2
        ).alias("total_transport_cost"),

        F.round(
            F.sum("fuel_cost"), 2
        ).alias("total_fuel_cost"),

        F.round(
            F.sum("distance_km"), 2
        ).alias("total_cost_distance_km")
    )

    .withColumn(
        "cost_per_km",
        F.round(
            F.expr(
                """try_divide(
                    total_transport_cost,
                    total_cost_distance_km
                )"""
            ), 2
        )
    )
)

display(vehicle_costs.limit(10))

# COMMAND ----------

vehicle_performance = (
    vehicles.select(
        "vehicle_id",
        "carrier_id",
        "vehicle_number",
        "vehicle_type",
        "fuel_type",
        "capacity_kg",
        "vehicle_status"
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
        vehicle_shipments,
        "vehicle_id",
        "left"
    )

    .join(
        vehicle_events,
        "vehicle_id",
        "left"
    )

    .join(
        vehicle_costs,
        "vehicle_id",
        "left"
    )

    .fillna(0, subset=[
        "total_shipments",
        "delivered_shipments",
        "delayed_shipments",
        "total_tracking_events",
        "breakdown_events",
        "delay_events",
        "exception_events",
        "shipments_with_breakdown"
    ])

    .withColumn(
        "delay_percentage",
        F.round(
            F.expr(
                "try_divide(delayed_shipments, delivered_shipments)"
            ) * 100, 2
        )
    )

    .withColumn(
        "exception_event_percentage",
        F.round(
            F.expr(
                "try_divide(exception_events, total_tracking_events)"
            ) * 100, 2
        )
    )

    .withColumn(
        "operational_risk",

        F.when(
            F.col("breakdown_events") >= 3,
            "High"
        )

        .when(
            F.col("breakdown_events") >= 1,
            "Medium"
        )

        .when(
            F.col("total_tracking_events") == 0,
            "Unknown"
        )

        .otherwise("Low")
    )
)

display(vehicle_performance)

# COMMAND ----------

save_gold_table(
    vehicle_performance,
    "vehicle_performance"
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     vehicle_id,
# MAGIC     vehicle_number,
# MAGIC     vehicle_type,
# MAGIC     carrier_name,
# MAGIC     total_shipments,
# MAGIC     breakdown_events,
# MAGIC     delay_events,
# MAGIC     exception_events,
# MAGIC     operational_risk,
# MAGIC     latest_event_timestamp
# MAGIC FROM logistics_catalog.gold.vehicle_performance
# MAGIC WHERE operational_risk = 'High'
# MAGIC ORDER BY breakdown_events DESC;

# COMMAND ----------

validation_tables = [
    "supplier_scorecard",
    "transport_cost_analysis",
    "carrier_performance",
    "vehicle_performance"
]

for table in validation_tables:

    count = spark.table(
        f"{gold}.{table}"
    ).count()

    print(f"{table}: {count} records")

# COMMAND ----------

silver_total = costs.agg(
    F.sum("total_transport_cost")
).first()[0]

gold_total = spark.table(
    f"{gold}.transport_cost_analysis"
).agg(
    F.sum("total_transport_cost")
).first()[0]

print("Silver transport cost:", silver_total)
print("Gold transport cost:", gold_total)

if silver_total == gold_total:
    print("Transport cost reconciliation: PASS")
else:
    print("Transport cost reconciliation: FAIL")

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN logistics_catalog.gold;