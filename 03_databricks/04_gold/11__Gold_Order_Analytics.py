# Databricks notebook source
from pyspark.sql import functions as F

catalog = "logistics_catalog"

silver = f"{catalog}.silver"
gold = f"{catalog}.gold"
quality = f"{catalog}.quality"

# COMMAND ----------

orders = spark.table(f"{silver}.orders")
order_items = spark.table(f"{silver}.order_items")
customers = spark.table(f"{silver}.customers")
warehouses = spark.table(f"{silver}.warehouses")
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

# MAGIC %md Order fulfillment
# MAGIC

# COMMAND ----------

order_item_metrics = (
    order_items.groupBy("order_id")

    .agg(
        F.countDistinct("order_item_id").alias(
            "total_order_items"
        ),

        F.countDistinct("product_id").alias(
            "total_unique_products"
        ),

        F.sum("quantity").alias(
            "total_ordered_quantity"
        ),

        F.round(
            F.sum("discount"), 2
        ).alias("total_discount"),

        F.round(
            F.sum("total_item_value"), 2
        ).alias("calculated_order_value"),

        F.sum(
            F.when(
                F.col("item_status") == "Shipped",
                F.col("quantity")
            ).otherwise(0)
        ).alias("shipped_quantity"),

        F.sum(
            F.when(
                F.col("item_status") == "Cancelled",
                F.col("quantity")
            ).otherwise(0)
        ).alias("cancelled_quantity"),

        F.sum(
            F.when(
                F.col("item_status").isin(
                    "Pending", "Allocated"
                ),
                F.col("quantity")
            ).otherwise(0)
        ).alias("pending_quantity")
    )
)

display(order_item_metrics.limit(10))

# COMMAND ----------

order_shipment_metrics = (
    tracking.groupBy("order_id")

    .agg(
        F.countDistinct("shipment_id").alias(
            "total_shipments"
        ),

        F.count(
            F.when(
                F.col("shipment_status") == "Delivered", 1
            )
        ).alias("delivered_shipments"),

        F.count(
            F.when(
                F.col("shipment_status") == "In Transit", 1
            )
        ).alias("in_transit_shipments"),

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

        F.min("shipment_date").alias(
            "first_shipment_date"
        ),

        F.max(
            F.when(
                F.col("shipment_status") == "Delivered",
                F.col("actual_delivery_date")
            )
        ).alias("last_delivery_date")
    )
)

display(order_shipment_metrics.limit(10))

# COMMAND ----------

order_fulfillment = (
    orders.select(
        "order_id",
        "customer_id",
        "warehouse_id",
        "order_date",
        "required_delivery_date",
        "order_status",
        "shipping_city",
        "shipping_region",
        "payment_method",
        "order_priority",
        "total_order_value"
    )

    .join(
        customers.select(
            "customer_id",
            "customer_name"
        ),
        "customer_id",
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
        order_item_metrics,
        "order_id",
        "left"
    )

    .join(
        order_shipment_metrics,
        "order_id",
        "left"
    )

    .fillna(0, subset=[
        "total_order_items",
        "total_unique_products",
        "total_ordered_quantity",
        "shipped_quantity",
        "cancelled_quantity",
        "pending_quantity",
        "total_shipments",
        "delivered_shipments",
        "in_transit_shipments",
        "delayed_shipments",
        "failed_shipments",
        "returned_shipments"
    ])
)

display(order_fulfillment.limit(10))

# COMMAND ----------

order_fulfillment = (
    order_fulfillment

    .withColumn(
        "net_ordered_quantity",
        F.col("total_ordered_quantity") -
        F.col("cancelled_quantity")
    )

    .withColumn(
        "item_shipping_percentage",
        F.round(
            F.expr(
                "try_divide(shipped_quantity, net_ordered_quantity)"
            ) * 100, 2
        )
    )

    .withColumn(
        "shipment_completion_percentage",
        F.round(
            F.expr(
                "try_divide(delivered_shipments, total_shipments)"
            ) * 100, 2
        )
    )

    .withColumn(
        "order_processing_days",
        F.datediff(
            F.col("first_shipment_date"),
            F.col("order_date")
        )
    )

    .withColumn(
        "order_delivery_days",
        F.when(
            F.col("order_status") == "Delivered",
            F.datediff(
                F.col("last_delivery_date"),
                F.col("order_date")
            )
        )
    )

    .withColumn(
        "order_value_difference",
        F.round(
            F.col("total_order_value") -
            F.col("calculated_order_value"), 2
        )
    )
)

display(order_fulfillment.limit(10))

# COMMAND ----------

order_fulfillment = (
    order_fulfillment

    .withColumn(
        "fulfillment_status",

        F.when(
            F.col("order_status") == "Cancelled",
            "Cancelled"
        )

        .when(
            F.col("order_status") == "Returned",
            "Returned"
        )

        .when(
            F.col("order_status") == "Failed",
            "Failed"
        )

        .when(
            (F.col("order_status") == "Delivered") &
            (F.col("total_shipments") > 0) &
            (F.col("delivered_shipments") ==
             F.col("total_shipments")),
            "Fully Delivered"
        )

        .when(
            F.col("order_status") == "Delivered",
            "Delivery Verification Required"
        )

        .when(
            F.col("delivered_shipments") > 0,
            "Partially Delivered"
        )

        .when(
            F.col("in_transit_shipments") > 0,
            "In Transit"
        )

        .when(
            F.col("total_shipments") == 0,
            "Awaiting Shipment"
        )

        .otherwise("Processing")
    )

    .withColumn(
        "order_delay_status",

        F.when(
            F.col("fulfillment_status").isin(
                "Cancelled", "Returned", "Failed"
            ),
            "Not Applicable"
        )

        .when(
            F.col("fulfillment_status") ==
            "Delivery Verification Required",
            "Unknown"
        )

        .when(
            (F.col("fulfillment_status") == "Fully Delivered") &
            (F.col("last_delivery_date") >
             F.col("required_delivery_date")),
            "Delivered Late"
        )

        .when(
            (F.col("fulfillment_status") == "Fully Delivered") &
            (F.col("last_delivery_date") <=
             F.col("required_delivery_date")),
            "Delivered On Time"
        )

        .when(
            F.current_date() >
            F.col("required_delivery_date"),
            "Overdue"
        )

        .otherwise("Within Schedule")
    )
)

display(order_fulfillment.limit(20))

# COMMAND ----------

save_gold_table(
    order_fulfillment,
    "order_fulfillment"
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_orders,
# MAGIC
# MAGIC     COUNT_IF(order_status = 'Delivered')
# MAGIC         AS reported_delivered_orders,
# MAGIC
# MAGIC     COUNT_IF(fulfillment_status = 'Fully Delivered')
# MAGIC         AS verified_delivered_orders,
# MAGIC
# MAGIC     COUNT_IF(fulfillment_status = 'Partially Delivered')
# MAGIC         AS partially_delivered_orders,
# MAGIC
# MAGIC     COUNT_IF(fulfillment_status = 'Awaiting Shipment')
# MAGIC         AS awaiting_shipment_orders,
# MAGIC
# MAGIC     COUNT_IF(order_delay_status = 'Overdue')
# MAGIC         AS overdue_orders,
# MAGIC
# MAGIC     COUNT_IF(fulfillment_status = 'Cancelled')
# MAGIC         AS cancelled_orders,
# MAGIC
# MAGIC     ROUND(
# MAGIC         TRY_DIVIDE(
# MAGIC             COUNT_IF(fulfillment_status = 'Fully Delivered'),
# MAGIC             COUNT(*)
# MAGIC         ) * 100, 2
# MAGIC     ) AS order_fulfillment_percentage,
# MAGIC
# MAGIC     ROUND(SUM(total_order_value), 2)
# MAGIC         AS total_booked_order_value,
# MAGIC
# MAGIC     ROUND(AVG(total_order_value), 2)
# MAGIC         AS average_order_value
# MAGIC
# MAGIC FROM logistics_catalog.gold.order_fulfillment;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     shipping_region,
# MAGIC     COUNT(*) AS total_orders,
# MAGIC
# MAGIC     COUNT_IF(fulfillment_status = 'Fully Delivered')
# MAGIC         AS fulfilled_orders,
# MAGIC
# MAGIC     COUNT_IF(order_delay_status = 'Overdue')
# MAGIC         AS overdue_orders,
# MAGIC
# MAGIC     ROUND(
# MAGIC         TRY_DIVIDE(
# MAGIC             COUNT_IF(fulfillment_status = 'Fully Delivered'),
# MAGIC             COUNT(*)
# MAGIC         ) * 100, 2
# MAGIC     ) AS fulfillment_percentage,
# MAGIC
# MAGIC     ROUND(SUM(total_order_value), 2)
# MAGIC         AS total_order_value
# MAGIC
# MAGIC FROM logistics_catalog.gold.order_fulfillment
# MAGIC GROUP BY shipping_region
# MAGIC ORDER BY total_orders DESC;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     order_id,
# MAGIC     customer_id,
# MAGIC     warehouse_name,
# MAGIC     shipping_city,
# MAGIC     order_priority,
# MAGIC     order_date,
# MAGIC     required_delivery_date,
# MAGIC     fulfillment_status,
# MAGIC     total_order_value,
# MAGIC
# MAGIC     DATEDIFF(
# MAGIC         CURRENT_DATE(),
# MAGIC         required_delivery_date
# MAGIC     ) AS overdue_days
# MAGIC
# MAGIC FROM logistics_catalog.gold.order_fulfillment
# MAGIC
# MAGIC WHERE order_delay_status = 'Overdue'
# MAGIC AND UPPER(order_priority) IN ('HIGH', 'CRITICAL')
# MAGIC
# MAGIC ORDER BY overdue_days DESC;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     DATE_TRUNC('MONTH', order_date) AS order_month,
# MAGIC
# MAGIC     COUNT(*) AS total_orders,
# MAGIC
# MAGIC     COUNT_IF(fulfillment_status = 'Fully Delivered')
# MAGIC         AS fulfilled_orders,
# MAGIC
# MAGIC     COUNT_IF(fulfillment_status = 'Cancelled')
# MAGIC         AS cancelled_orders,
# MAGIC
# MAGIC     ROUND(SUM(total_order_value), 2)
# MAGIC         AS total_order_value
# MAGIC
# MAGIC FROM logistics_catalog.gold.order_fulfillment
# MAGIC
# MAGIC GROUP BY DATE_TRUNC('MONTH', order_date)
# MAGIC
# MAGIC ORDER BY order_month;

# COMMAND ----------

silver_count = orders.count()

gold_df = spark.table(f"{gold}.order_fulfillment")

gold_count = gold_df.count()

unique_orders = gold_df.select(
    "order_id"
).distinct().count()

print("Silver orders:", silver_count)
print("Gold orders:", gold_count)
print("Unique Gold orders:", unique_orders)

assert silver_count == gold_count == unique_orders, \
    "Order fulfillment validation failed"

print("Order fulfillment validation: PASS")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     order_id,
# MAGIC     total_order_value,
# MAGIC     calculated_order_value,
# MAGIC     order_value_difference,
# MAGIC     total_order_items
# MAGIC
# MAGIC FROM logistics_catalog.gold.order_fulfillment
# MAGIC
# MAGIC WHERE ABS(order_value_difference) > 0.01
# MAGIC OR total_order_items = 0
# MAGIC
# MAGIC ORDER BY ABS(order_value_difference) DESC;

# COMMAND ----------

order_quality_issues = (
    spark.table(f"{gold}.order_fulfillment")

    .filter(
        (F.abs(F.col("order_value_difference")) > 0.01) |
        (F.col("total_order_items") == 0) |
        (F.col("fulfillment_status") ==
         "Delivery Verification Required") |
        (F.col("order_processing_days") < 0) |
        (F.col("order_delivery_days") < 0)
    )

    .withColumn(
        "_quality_checked_timestamp",
        F.current_timestamp()
    )
)

(
    order_quality_issues.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.order_fulfillment_issues"
    )
)

print(
    "Orders requiring investigation:",
    order_quality_issues.count()
)

# COMMAND ----------

expected_gold_tables = [
    "shipment_tracking",
    "delivery_performance",
    "shipment_delay_analysis",
    "inventory_health",
    "warehouse_performance",
    "daily_inventory_trends",
    "supplier_scorecard",
    "transport_cost_analysis",
    "carrier_performance",
    "vehicle_performance",
    "order_fulfillment"
]

validation_results = []

for table_name in expected_gold_tables:

    full_name = f"{gold}.{table_name}"

    if spark.catalog.tableExists(full_name):

        record_count = spark.table(full_name).count()

        status = (
            "PASS" if record_count > 0
            else "EMPTY"
        )

    else:

        record_count = 0
        status = "MISSING"

    validation_results.append((
        table_name,
        record_count,
        status
    ))

gold_validation = spark.createDataFrame(
    validation_results,
    [
        "table_name",
        "record_count",
        "validation_status"
    ]
)

display(gold_validation)

# COMMAND ----------

(
    gold_validation
    .withColumn(
        "validation_timestamp",
        F.current_timestamp()
    )
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.gold_validation_summary"
    )
)

print("Gold validation summary saved successfully.")

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN logistics_catalog.gold;