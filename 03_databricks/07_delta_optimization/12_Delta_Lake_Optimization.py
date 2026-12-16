# Databricks notebook source
from pyspark.sql import functions as F

catalog = "logistics_catalog"

bronze = f"{catalog}.bronze"
silver = f"{catalog}.silver"
gold = f"{catalog}.gold"
quality = f"{catalog}.quality"

print("Delta Lake optimization configuration completed.")

# COMMAND ----------

optimization_tables = [

    f"{bronze}.shipments",
    f"{bronze}.vehicle_events",
    f"{bronze}.inventory_daily_snapshots",

    f"{silver}.orders",
    f"{silver}.order_items",
    f"{silver}.shipments",
    f"{silver}.vehicle_events",
    f"{silver}.inventory",
    f"{silver}.inventory_daily_snapshots",
    f"{silver}.transport_costs",

    f"{gold}.shipment_tracking",
    f"{gold}.inventory_health",
    f"{gold}.daily_inventory_trends",
    f"{gold}.transport_cost_analysis",
    f"{gold}.order_fulfillment"

]

print("Tables selected:", len(optimization_tables))

# COMMAND ----------

def collect_table_statistics(tables):

    results = []

    for table in tables:

        details = spark.sql(
            f"DESCRIBE DETAIL {table}"
        ).first().asDict()

        results.append((
            table,
            details["format"],
            details["numFiles"],
            details["sizeInBytes"],
            str(details.get("partitionColumns", [])),
            str(details.get("clusteringColumns", []))
        ))

    return spark.createDataFrame(
        results,
        [
            "table_name",
            "storage_format",
            "number_of_files",
            "size_in_bytes",
            "partition_columns",
            "clustering_columns"
        ]
    ).withColumn(
        "size_in_mb",
        F.round(
            F.col("size_in_bytes") / (1024 * 1024),
            4
        )
    )

# COMMAND ----------

before_optimization = collect_table_statistics(
    optimization_tables
)

display(before_optimization)

# COMMAND ----------

(
    before_optimization
    .withColumn(
        "captured_timestamp",
        F.current_timestamp()
    )
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.delta_statistics_before"
    )
)

# COMMAND ----------

# MAGIC %md Zorder

# COMMAND ----------

zorder_config = {

    f"{silver}.shipments":
        ["shipment_date", "warehouse_id"],

    f"{silver}.vehicle_events":
        ["shipment_id", "event_timestamp"],

    f"{silver}.orders":
        ["order_date", "warehouse_id"],

    f"{silver}.order_items":
        ["order_id", "product_id"],

    f"{silver}.inventory":
        ["warehouse_id", "product_id"],

    f"{silver}.inventory_daily_snapshots":
        ["snapshot_date", "warehouse_id"],

    f"{silver}.transport_costs":
        ["shipment_id", "carrier_id"],

    f"{gold}.shipment_tracking":
        ["shipment_date", "warehouse_id"],

    f"{gold}.inventory_health":
        ["warehouse_id", "product_id"],

    f"{gold}.daily_inventory_trends":
        ["snapshot_date", "warehouse_id"],

    f"{gold}.transport_cost_analysis":
        ["cost_month", "carrier_id"],

    f"{gold}.order_fulfillment":
        ["order_date", "warehouse_id"]

}

print("Tables selected for Z-ORDER:", len(zorder_config))

# COMMAND ----------

optimization_results = []

for table in optimization_tables:

    try:

        if table in zorder_config:

            columns = ", ".join(zorder_config[table])

            spark.sql(f"""
                OPTIMIZE {table}
                ZORDER BY ({columns})
            """).collect()

            method = "ZORDER"
            message = f"ZORDER BY ({columns})"

        else:

            spark.sql(
                f"OPTIMIZE {table}"
            ).collect()

            method = "OPTIMIZE"
            message = "Standard optimization"

        optimization_results.append(
            (table, method, "SUCCESS", message)
        )

        print(f"SUCCESS: {table} | {method}")

    except Exception as e:

        optimization_results.append(
            (table, "OPTIMIZE/ZORDER", "FAILED", str(e)[:1000])
        )

        print(f"FAILED: {table}")
        print(str(e)[:1000])

# COMMAND ----------

optimization_report = spark.createDataFrame(
    optimization_results,
    [
        "table_name",
        "optimization_method",
        "execution_status",
        "message"
    ]
).withColumn(
    "execution_timestamp",
    F.current_timestamp()
)

display(optimization_report)

(
    optimization_report.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.delta_optimization_report"
    )
)

# COMMAND ----------

zorder_results = []

for table, columns in zorder_config.items():

    history = spark.sql(
        f"DESCRIBE HISTORY {table}"
    )

    latest_optimize = (
        history
        .filter(F.col("operation") == "OPTIMIZE")
        .orderBy(F.desc("version"))
        .first()
    )

    actual_columns = ""

    if latest_optimize:

        parameters = (
            latest_optimize["operationParameters"] or {}
        )

        actual_columns = parameters.get("zOrderBy", "")

    execution_success = any(
        row[0] == table and
        row[1] == "ZORDER" and
        row[2] == "SUCCESS"
        for row in optimization_results
    )

    status = (
        "PASS"
        if execution_success and
        all(c in actual_columns for c in columns)
        else "CHECK REQUIRED"
    )

    zorder_results.append((
        table,
        ", ".join(columns),
        actual_columns,
        status
    ))

zorder_report = spark.createDataFrame(
    zorder_results,
    [
        "table_name",
        "expected_zorder_columns",
        "actual_zorder_columns",
        "verification_status"
    ]
)

display(zorder_report)

# COMMAND ----------

(
    zorder_report
    .withColumn(
        "verification_timestamp",
        F.current_timestamp()
    )
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.delta_zorder_report"
    )
)

# COMMAND ----------

after_optimization = collect_table_statistics(
    optimization_tables
)

display(after_optimization)

(
    after_optimization
    .withColumn(
        "captured_timestamp",
        F.current_timestamp()
    )
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.delta_statistics_after"
    )
)

# COMMAND ----------

before = spark.table(
    f"{quality}.delta_statistics_before"
).alias("b")

after = spark.table(
    f"{quality}.delta_statistics_after"
).alias("a")

optimization_comparison = (
    before.join(
        after,
        "table_name",
        "inner"
    )

    .select(
        "table_name",

        F.col("b.number_of_files").alias(
            "files_before"
        ),

        F.col("a.number_of_files").alias(
            "files_after"
        ),

        F.col("b.size_in_mb").alias(
            "size_before_mb"
        ),

        F.col("a.size_in_mb").alias(
            "size_after_mb"
        )
    )

    .withColumn(
        "files_reduced",
        F.col("files_before") -
        F.col("files_after")
    )

    .withColumn(
        "file_reduction_percentage",
        F.round(
            F.expr(
                "try_divide(files_reduced, files_before)"
            ) * 100, 2
        )
    )
)

display(optimization_comparison)

# COMMAND ----------

# MAGIC %md Delta Lake history and time travel
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE HISTORY logistics_catalog.bronze.shipments;

# COMMAND ----------

history = spark.sql(
    f"DESCRIBE HISTORY {bronze}.shipments"
)

versions = history.agg(
    F.min("version").alias("oldest_version"),
    F.max("version").alias("latest_version")
).first()

oldest_version = versions["oldest_version"]
latest_version = versions["latest_version"]

print("Oldest version:", oldest_version)
print("Latest version:", latest_version)

# COMMAND ----------

historical_shipments = spark.sql(f"""
    SELECT *
    FROM {bronze}.shipments
    VERSION AS OF {oldest_version}
""")

current_shipments = spark.table(
    f"{bronze}.shipments"
)

print(
    "Historical shipment count:",
    historical_shipments.count()
)

print(
    "Current shipment count:",
    current_shipments.count()
)

# COMMAND ----------

new_shipments = (
    current_shipments.join(
        historical_shipments.select(
            "shipment_id"
        ).distinct(),

        "shipment_id",

        "left_anti"
    )
)

display(new_shipments)

print(
    "New shipment records:",
    new_shipments.count()
)

# COMMAND ----------

# MAGIC %md Change Data Feed (CDF)

# COMMAND ----------

cdf_tables = [
    "shipments",
    "orders",
    "order_items",
    "vehicle_events",
    "inventory",
    "inventory_daily_snapshots",
    "transport_costs"
]

for table in cdf_tables:

    try:

        spark.sql(f"""
            ALTER TABLE {silver}.{table}
            SET TBLPROPERTIES (
                'delta.enableChangeDataFeed' = 'true'
            )
        """)

        print(f"CDF enabled: {table}")

    except Exception as e:

        print(f"FAILED: {table}")
        print(str(e)[:500])

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TBLPROPERTIES logistics_catalog.silver.shipments;

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {quality}.cdf_demo (
    shipment_id STRING,
    shipment_status STRING
)
USING DELTA
TBLPROPERTIES (
    'delta.enableChangeDataFeed' = 'true'
)
""")

start_version = spark.sql(
    f"DESCRIBE HISTORY {quality}.cdf_demo"
).agg(
    F.max("version")
).first()[0]

print("CDF demonstration table created.")
print("Starting version:", start_version)

# COMMAND ----------

# Insert new shipments

spark.sql(f"""
INSERT INTO {quality}.cdf_demo
VALUES
    ('DEMO001', 'In Transit'),
    ('DEMO002', 'In Transit')
""")

# Update shipment status

spark.sql(f"""
UPDATE {quality}.cdf_demo
SET shipment_status = 'Delivered'
WHERE shipment_id = 'DEMO001'
""")

# Delete a shipment

spark.sql(f"""
DELETE FROM {quality}.cdf_demo
WHERE shipment_id = 'DEMO002'
""")

print("CDF demonstration operations completed.")

# COMMAND ----------

changes = spark.sql(f"""
SELECT *
FROM table_changes(
    '{quality}.cdf_demo',
    {start_version + 1}
)
""")

display(
    changes.orderBy("_commit_version")
)

# COMMAND ----------

# MAGIC %md VACUUM
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC VACUUM logistics_catalog.silver.shipments
# MAGIC RETAIN 168 HOURS DRY RUN;

# COMMAND ----------



# COMMAND ----------

