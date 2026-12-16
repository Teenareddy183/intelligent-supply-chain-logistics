# Databricks notebook source
# MAGIC %sql
# MAGIC CREATE CATALOG IF NOT EXISTS logistics_catalog
# MAGIC COMMENT 'Intelligent Supply Chain and Logistics Management Platform';

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG logistics_catalog;
# MAGIC
# MAGIC SELECT current_catalog();

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS logistics_catalog.bronze;
# MAGIC CREATE SCHEMA IF NOT EXISTS logistics_catalog.silver;
# MAGIC CREATE SCHEMA IF NOT EXISTS logistics_catalog.gold;
# MAGIC CREATE SCHEMA IF NOT EXISTS logistics_catalog.quality;
# MAGIC CREATE SCHEMA IF NOT EXISTS logistics_catalog.ml;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW SCHEMAS IN logistics_catalog;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE VOLUME IF NOT EXISTS logistics_catalog.bronze.logistics_files;
# MAGIC
# MAGIC CREATE VOLUME IF NOT EXISTS logistics_catalog.bronze.policy_documents;

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW VOLUMES IN logistics_catalog.bronze;

# COMMAND ----------

base_path = "/Volumes/logistics_catalog/bronze/logistics_files/raw"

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

for dataset in datasets:
    dbutils.fs.mkdirs(f"{base_path}/{dataset}")

print("All 13 dataset folders created successfully.")

# COMMAND ----------

base_path = "/Volumes/logistics_catalog/bronze/logistics_files/raw"

for dataset in datasets:
    files = dbutils.fs.ls(f"{base_path}/{dataset}")

    csv_files = [f.name for f in files if f.name.endswith(".csv")]

    if csv_files:
        print(f"{dataset}: {csv_files} - SUCCESS")
    else:
        print(f"{dataset}: MISSING FILE")

# COMMAND ----------

base_path = "/Volumes/logistics_catalog/bronze/logistics_files"

additional_folders = [
    "event_stream/vehicle_events",
    "checkpoints",
    "schema_locations",
    "quarantine",
    "exports/snowflake",
    "exports/fabric",
    "logs",
    "ml_artifacts"
]

for folder in additional_folders:
    dbutils.fs.mkdirs(f"{base_path}/{folder}")

print("All additional project folders created successfully.")

# COMMAND ----------

display(dbutils.fs.ls(base_path))