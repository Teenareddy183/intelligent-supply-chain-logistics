# Databricks notebook source
# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS logistics_catalog.monitoring;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS logistics_catalog.monitoring.pipeline_audit (
# MAGIC     run_id STRING,
# MAGIC     pipeline_name STRING,
# MAGIC     start_time TIMESTAMP,
# MAGIC     end_time TIMESTAMP,
# MAGIC     duration_seconds DOUBLE,
# MAGIC     status STRING,
# MAGIC     tables_validated INT,
# MAGIC     error_message STRING,
# MAGIC     logged_at TIMESTAMP
# MAGIC )
# MAGIC USING DELTA;

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN logistics_catalog.monitoring;