# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql.window import Window

catalog = "logistics_catalog"

silver = f"{catalog}.silver"
gold = f"{catalog}.gold"
quality = f"{catalog}.quality"

# COMMAND ----------

inventory = spark.table(f"{silver}.inventory")

snapshots = spark.table(
    f"{silver}.inventory_daily_snapshots"
)

products = spark.table(f"{silver}.products")

warehouses = spark.table(f"{silver}.warehouses")

shipments = spark.table(f"{silver}.shipments")

print("Required Silver tables loaded successfully.")

# COMMAND ----------

inventory.printSchema()
snapshots.printSchema()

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

# MAGIC %md Inventory health

# COMMAND ----------

inventory_window = Window.partitionBy(
    "warehouse_id",
    "product_id"
).orderBy(
    F.col("snapshot_date").desc(),
    F.col("snapshot_id").desc()
)

latest_inventory = (
    snapshots
    .withColumn(
        "row_number",
        F.row_number().over(inventory_window)
    )
    .filter(F.col("row_number") == 1)
    .drop("row_number")
)

display(latest_inventory.limit(10))

# COMMAND ----------

inventory_health = (
    latest_inventory.select(
        "snapshot_id",
        "warehouse_id",
        "product_id",
        "snapshot_date",
        "closing_stock",
        "reserved_qty",
        "damaged_qty",
        "inventory_value"
    )

    .join(
        products.select(
            "product_id",
            "product_name",
            "reorder_level",
            "safety_stock"
        ),
        "product_id",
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
)

display(inventory_health.limit(10))

# COMMAND ----------

inventory_health = (
    inventory_health

    .withColumn(
        "available_stock",
        F.col("closing_stock") -
        F.col("reserved_qty")
    )

    .withColumn(
        "stock_status",

        F.when(
            F.col("available_stock") <= 0,
            "Out of Stock"
        )

        .when(
            F.col("reorder_level").isNull() |
            F.col("safety_stock").isNull(),
            "Unknown Threshold"
        )

        .when(
            F.col("available_stock") <
            F.col("safety_stock"),
            "Critical Stock"
        )

        .when(
            F.col("available_stock") <=
            F.col("reorder_level"),
            "Low Stock"
        )

        .otherwise("Healthy Stock")
    )

    .withColumn(
        "replenishment_required",
        F.when(
            F.col("stock_status").isin(
                "Out of Stock",
                "Critical Stock",
                "Low Stock"
            ), "Yes"
        )
        .when(
            F.col("stock_status") == "Unknown Threshold",
            "Unknown"
        )
        .otherwise("No")
    )

    .withColumn(
        "snapshot_age_days",
        F.datediff(
            F.current_date(),
            F.col("snapshot_date")
        )
    )
)

display(inventory_health.limit(20))

# COMMAND ----------

save_gold_table(
    inventory_health,
    "inventory_health"
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     stock_status,
# MAGIC     COUNT(*) AS warehouse_product_combinations,
# MAGIC     SUM(available_stock) AS total_available_stock,
# MAGIC     ROUND(SUM(inventory_value), 2) AS inventory_value
# MAGIC FROM logistics_catalog.gold.inventory_health
# MAGIC GROUP BY stock_status
# MAGIC ORDER BY warehouse_product_combinations DESC;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     warehouse_name,
# MAGIC     product_name,
# MAGIC     available_stock,
# MAGIC     reorder_level,
# MAGIC     safety_stock,
# MAGIC     stock_status,
# MAGIC     snapshot_date
# MAGIC FROM logistics_catalog.gold.inventory_health
# MAGIC WHERE replenishment_required = 'Yes'
# MAGIC ORDER BY available_stock ASC
# MAGIC LIMIT 20;

# COMMAND ----------

# MAGIC %md Warehouse performance

# COMMAND ----------

health = spark.table(f"{gold}.inventory_health")

warehouse_stock = (
    health.groupBy("warehouse_id")

    .agg(
        F.countDistinct("product_id").alias(
            "total_products"
        ),

        F.sum("closing_stock").alias(
            "total_stock"
        ),

        F.sum("available_stock").alias(
            "total_available_stock"
        ),

        F.sum("reserved_qty").alias(
            "total_reserved_stock"
        ),

        F.round(
            F.sum("inventory_value"), 2
        ).alias("total_inventory_value"),

        F.count(
            F.when(
                F.col("stock_status") == "Out of Stock",
                1
            )
        ).alias("stockout_products"),

        F.count(
            F.when(
                F.col("stock_status") == "Low Stock",
                1
            )
        ).alias("low_stock_products"),

        F.count(
            F.when(
                F.col("stock_status") == "Critical Stock",
                1
            )
        ).alias("critical_stock_products"),

        F.min("snapshot_date").alias(
            "oldest_snapshot_date"
        ),

        F.max("snapshot_date").alias(
            "latest_snapshot_date"
        )
    )
)

display(warehouse_stock)

# COMMAND ----------

tracking = spark.table(f"{gold}.shipment_tracking")

warehouse_shipments = (
    tracking.groupBy("warehouse_id")

    .agg(
        F.count("*").alias("total_shipments"),

        F.count(
            F.when(
                F.col("shipment_status") == "Delivered",
                1
            )
        ).alias("delivered_shipments"),

        F.count(
            F.when(
                F.col("delivery_performance_status") ==
                "On-Time Delivery",
                1
            )
        ).alias("on_time_shipments"),

        F.count(
            F.when(
                F.col("delivery_performance_status") ==
                "Delayed Delivery",
                1
            )
        ).alias("delayed_shipments"),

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

display(warehouse_shipments)

# COMMAND ----------

warehouse_performance = (
    warehouses.select(
        "warehouse_id",
        "warehouse_name",
        "city",
        "storage_capacity"
    )

    .join(
        warehouse_stock,
        "warehouse_id",
        "left"
    )

    .join(
        warehouse_shipments,
        "warehouse_id",
        "left"
    )

    .withColumn(
        "on_time_delivery_percentage",
        F.round(
            F.expr(
                "try_divide(on_time_shipments, delivered_shipments)"
            ) * 100,
            2
        )
    )

    .withColumn(
        "stockout_percentage",
        F.round(
            F.expr(
                "try_divide(stockout_products, total_products)"
            ) * 100,
            2
        )
    )

    .withColumn(
        "stock_to_capacity_percentage",
        F.round(
            F.expr(
                "try_divide(total_stock, storage_capacity)"
            ) * 100,
            2
        )
    )
)

display(warehouse_performance)

# COMMAND ----------

save_gold_table(
    warehouse_performance,
    "warehouse_performance"
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     warehouse_name,
# MAGIC     city,
# MAGIC     total_products,
# MAGIC     total_stock,
# MAGIC     stockout_products,
# MAGIC     total_inventory_value,
# MAGIC     stock_to_capacity_percentage,
# MAGIC     on_time_delivery_percentage
# MAGIC FROM logistics_catalog.gold.warehouse_performance
# MAGIC ORDER BY total_inventory_value DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC Daily inventory trends

# COMMAND ----------

daily_inventory_trends = (
    snapshots

    .groupBy(
        "snapshot_date",
        "warehouse_id"
    )

    .agg(
        F.countDistinct("product_id").alias(
            "total_products"
        ),

        F.sum("opening_stock").alias(
            "total_opening_stock"
        ),

        F.sum("received_qty").alias(
            "total_received_stock"
        ),

        F.sum("dispatched_qty").alias(
            "total_dispatched_stock"
        ),

        F.sum("reserved_qty").alias(
            "total_reserved_stock"
        ),

        F.sum("damaged_qty").alias(
            "total_damaged_stock"
        ),

        F.sum("closing_stock").alias(
            "total_closing_stock"
        ),

        F.round(
            F.sum("inventory_value"), 2
        ).alias("total_inventory_value"),

        F.count(
            F.when(
                F.col("closing_stock") == 0,
                1
            )
        ).alias("stockout_products")
    )

    .withColumn(
        "net_stock_movement",
        F.col("total_received_stock") -
        F.col("total_dispatched_stock")
    )

    .withColumn(
        "stockout_percentage",
        F.round(
            F.expr(
                "try_divide(stockout_products, total_products)"
            ) * 100,
            2
        )
    )

    .join(
        warehouses.select(
            "warehouse_id",
            "warehouse_name"
        ),
        "warehouse_id",
        "left"
    )
)

display(
    daily_inventory_trends.orderBy(
        F.desc("snapshot_date")
    )
)

# COMMAND ----------

save_gold_table(
    daily_inventory_trends,
    "daily_inventory_trends"
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     snapshot_date,
# MAGIC     SUM(total_received_stock) AS received_stock,
# MAGIC     SUM(total_dispatched_stock) AS dispatched_stock,
# MAGIC     SUM(total_closing_stock) AS closing_stock,
# MAGIC     SUM(total_damaged_stock) AS damaged_stock
# MAGIC FROM logistics_catalog.gold.daily_inventory_trends
# MAGIC GROUP BY snapshot_date
# MAGIC ORDER BY snapshot_date;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     warehouse_name,
# MAGIC     SUM(stockout_products) AS stockout_product_days,
# MAGIC     ROUND(AVG(stockout_percentage), 2)
# MAGIC         AS avg_daily_stockout_percentage,
# MAGIC     SUM(total_dispatched_stock)
# MAGIC         AS total_dispatched_stock
# MAGIC FROM logistics_catalog.gold.daily_inventory_trends
# MAGIC GROUP BY warehouse_name
# MAGIC ORDER BY avg_daily_stockout_percentage DESC;

# COMMAND ----------

gold_tables = [
    "shipment_tracking",
    "delivery_performance",
    "shipment_delay_analysis",
    "inventory_health",
    "warehouse_performance",
    "daily_inventory_trends"
]

for table in gold_tables:

    count = spark.table(
        f"{gold}.{table}"
    ).count()

    print(f"{table}: {count} records")

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN logistics_catalog.gold;

# COMMAND ----------

