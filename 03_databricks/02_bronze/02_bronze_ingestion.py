# Databricks notebook source
from pyspark.sql import functions as F

catalog = "logistics_catalog"
schema = "bronze"

base_path = "/Volumes/logistics_catalog/bronze/logistics_files"
raw_path = f"{base_path}/raw"

datasets = [
    "suppliers",
    "products",
    "warehouses",
    "carriers",
    "vehicles",
    "customers",
    "orders",
    "order_items",
    "shipments",
    "vehicle_events",
    "inventory",
    "inventory_daily_snapshots",
    "transport_costs"
]

print("Bronze ingestion configuration completed.")

# COMMAND ----------

missing_files = []

for dataset in datasets:
    files = dbutils.fs.ls(f"{raw_path}/{dataset}")

    if any(f.name == f"{dataset}.csv" for f in files):
        print(f"{dataset}: AVAILABLE")
    else:
        missing_files.append(dataset)
        print(f"{dataset}: MISSING")

if missing_files:
    raise Exception(f"Missing datasets: {missing_files}")

print("\nAll 13 source datasets are available.")

# COMMAND ----------

ingestion_results = []

for dataset in datasets:

    source_path = f"{raw_path}/{dataset}/{dataset}.csv"
    target_table = f"{catalog}.{schema}.{dataset}"

    # Read raw CSV data
    df = (
        spark.read
        .format("csv")
        .option("header", "true")
        .option("inferSchema", "false")
        .option("mode", "PERMISSIVE")
        .load(source_path)
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_ingestion_timestamp", F.current_timestamp())
        .withColumn("_ingestion_date", F.current_date())
        .withColumn("_ingestion_type", F.lit("BATCH"))
    )

    source_count = df.count()

    # Write data into managed Delta table
    (
        df.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(target_table)
    )

    target_count = spark.table(target_table).count()

    status = "SUCCESS" if source_count == target_count else "MISMATCH"

    ingestion_results.append(
        (dataset, source_count, target_count, status)
    )

    print(f"{dataset}: {target_count} records ingested - {status}")

# COMMAND ----------

ingestion_summary = spark.createDataFrame(
    ingestion_results,
    [
        "dataset_name",
        "source_count",
        "bronze_count",
        "status"
    ]
)

display(ingestion_summary)

# COMMAND ----------

display(
    ingestion_summary.agg(
        F.sum("source_count").alias("total_source_records"),
        F.sum("bronze_count").alias("total_bronze_records"),
        F.count("*").alias("total_datasets")
    )
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN logistics_catalog.bronze;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE TABLE logistics_catalog.bronze.shipments;

# COMMAND ----------

