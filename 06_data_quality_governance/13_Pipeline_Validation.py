# Databricks notebook source
from pyspark.sql import functions as F

catalog = "logistics_catalog"

failures = []
results = []

# Validate required Silver tables
silver_tables = [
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

for table in silver_tables:

    full_name = f"{catalog}.silver.{table}"

    if not spark.catalog.tableExists(full_name):
        failures.append(f"Missing table: {full_name}")
        continue

    count = spark.table(full_name).count()

    status = "PASS" if count > 0 else "FAIL"

    results.append((full_name, count, status))

    if count == 0:
        failures.append(f"Empty table: {full_name}")

# Display validation results
validation_df = spark.createDataFrame(
    results,
    "table_name STRING, record_count LONG, status STRING"
)

display(validation_df)

# Fail the pipeline if validation fails
if failures:
    raise RuntimeError(
        "Pipeline validation failed:\n" +
        "\n".join(failures)
    )

print("All required Silver tables validated successfully.")

# COMMAND ----------

shipments = spark.table(
    "logistics_catalog.silver.shipments"
)

total_records = shipments.count()

null_ids = shipments.filter(
    F.col("shipment_id").isNull()
).count()

duplicate_ids = (
    shipments
    .groupBy("shipment_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

print("Total shipments:", total_records)
print("Missing shipment IDs:", null_ids)
print("Duplicate shipment IDs:", duplicate_ids)

assert total_records > 0, "Shipment table is empty"

assert null_ids == 0, "Missing shipment IDs detected"

assert duplicate_ids == 0, "Duplicate shipment IDs detected"

print("Shipment data quality validation PASSED")