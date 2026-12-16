# Databricks notebook source
from pyspark.sql import functions as F

catalog = "logistics_catalog"
bronze_schema = "bronze"
quality_schema = "quality"

primary_keys = {
    "suppliers": "supplier_id",
    "products": "product_id",
    "warehouses": "warehouse_id",
    "carriers": "carrier_id",
    "vehicles": "vehicle_id",
    "customers": "customer_id",
    "orders": "order_id",
    "order_items": "order_item_id",
    "shipments": "shipment_id",
    "vehicle_events": "event_id",
    "inventory": "inventory_id",
    "inventory_daily_snapshots": "snapshot_id",
    "transport_costs": "cost_id"
}

metadata_columns = [
    "_source_file",
    "_ingestion_timestamp",
    "_ingestion_date",
    "_ingestion_type"
]

print("Data profiling configuration completed.")

# COMMAND ----------

table_counts = []

for table in primary_keys:

    df = spark.table(f"{catalog}.{bronze_schema}.{table}")

    table_counts.append((
        table,
        df.count(),
        len(df.columns),
        len([c for c in df.columns if c not in metadata_columns])
    ))

count_summary = spark.createDataFrame(
    table_counts,
    [
        "table_name",
        "total_records",
        "total_columns",
        "business_columns"
    ]
)

display(count_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC Identify missing values

# COMMAND ----------

null_results = []

for table in primary_keys:

    df = spark.table(f"{catalog}.{bronze_schema}.{table}")

    columns = [
        c for c in df.columns
        if c not in metadata_columns
    ]

    expressions = [
        F.count("*").alias("total_records")
    ]

    for c in columns:
        expressions.append(
            F.count(
                F.when(
                    F.col(c).isNull() |
                    (F.trim(F.col(c).cast("string")) == ""),
                    1
                )
            ).alias(c)
        )

    result = df.agg(*expressions).first()

    total = result["total_records"]

    for c in columns:

        missing = result[c]

        null_results.append((
            table,
            c,
            total,
            missing,
            round(missing * 100.0 / total, 2) if total else 0.0
        ))

null_summary = spark.createDataFrame(
    null_results,
    [
        "table_name",
        "column_name",
        "total_records",
        "missing_values",
        "missing_percentage"
    ]
)

display(
    null_summary
    .filter(F.col("missing_values") > 0)
    .orderBy(F.desc("missing_percentage"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC duplicate values

# COMMAND ----------

duplicate_results = []

for table, pk in primary_keys.items():

    df = spark.table(f"{catalog}.{bronze_schema}.{table}")

    normalized_key = F.upper(F.trim(F.col(pk)))

    valid_keys = (
        df.select(normalized_key.alias("primary_key"))
        .filter(
            F.col("primary_key").isNotNull() &
            (F.col("primary_key") != "")
        )
    )

    total_records = df.count()
    valid_count = valid_keys.count()
    unique_keys = valid_keys.distinct().count()

    duplicate_groups = (
        valid_keys.groupBy("primary_key")
        .count()
        .filter(F.col("count") > 1)
    )

    duplicate_key_count = duplicate_groups.count()

    duplicate_results.append((
        table,
        pk,
        total_records,
        total_records - valid_count,
        unique_keys,
        duplicate_key_count,
        valid_count - unique_keys
    ))

duplicate_summary = spark.createDataFrame(
    duplicate_results,
    [
        "table_name",
        "primary_key",
        "total_records",
        "missing_primary_keys",
        "unique_primary_keys",
        "duplicate_key_groups",
        "excess_duplicate_records"
    ]
)

display(duplicate_summary)

# COMMAND ----------

exact_duplicate_results = []

for table in primary_keys:

    df = spark.table(f"{catalog}.{bronze_schema}.{table}")

    business_columns = [
        c for c in df.columns
        if c not in metadata_columns
    ]

    business_df = df.select(*business_columns)

    total = business_df.count()
    distinct_records = business_df.distinct().count()

    exact_duplicate_results.append((
        table,
        total,
        distinct_records,
        total - distinct_records
    ))

exact_duplicate_summary = spark.createDataFrame(
    exact_duplicate_results,
    [
        "table_name",
        "total_records",
        "distinct_records",
        "exact_duplicate_records"
    ]
)

display(exact_duplicate_summary)

# COMMAND ----------

status_columns = {
    "suppliers": ["supplier_status"],
    "products": ["product_status"],
    "warehouses": ["warehouse_status"],
    "carriers": ["carrier_status"],
    "vehicles": ["vehicle_status"],
    "customers": ["customer_status"],
    "orders": ["order_status"],
    "order_items": ["item_status"],
    "shipments": ["shipment_status", "delivery_status"],
    "vehicle_events": ["event_type", "event_status"]
}

status_results = []

for table, columns in status_columns.items():

    df = spark.table(f"{catalog}.{bronze_schema}.{table}")

    for column in columns:

        result = (
            df.groupBy(column)
            .count()
            .select(
                F.lit(table).alias("table_name"),
                F.lit(column).alias("column_name"),
                F.col(column).cast("string").alias("status_value"),
                F.col("count").alias("record_count")
            )
        )

        status_results.append(result)

status_summary = status_results[0]

for result in status_results[1:]:
    status_summary = status_summary.unionByName(result)

display(
    status_summary.orderBy(
        "table_name",
        "column_name",
        F.desc("record_count")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC Foreign-key relation

# COMMAND ----------

foreign_keys = [
    ("products", "supplier_id", "suppliers", "supplier_id"),

    ("vehicles", "carrier_id", "carriers", "carrier_id"),

    ("orders", "customer_id", "customers", "customer_id"),
    ("orders", "warehouse_id", "warehouses", "warehouse_id"),

    ("order_items", "order_id", "orders", "order_id"),
    ("order_items", "product_id", "products", "product_id"),
    ("order_items", "supplier_id", "suppliers", "supplier_id"),

    ("shipments", "order_id", "orders", "order_id"),
    ("shipments", "warehouse_id", "warehouses", "warehouse_id"),
    ("shipments", "carrier_id", "carriers", "carrier_id"),
    ("shipments", "vehicle_id", "vehicles", "vehicle_id"),
    ("shipments", "supplier_id", "suppliers", "supplier_id"),

    ("vehicle_events", "shipment_id", "shipments", "shipment_id"),
    ("vehicle_events", "vehicle_id", "vehicles", "vehicle_id"),

    ("inventory", "warehouse_id", "warehouses", "warehouse_id"),
    ("inventory", "product_id", "products", "product_id"),

    ("inventory_daily_snapshots", "warehouse_id",
     "warehouses", "warehouse_id"),

    ("inventory_daily_snapshots", "product_id",
     "products", "product_id"),

    ("transport_costs", "shipment_id", "shipments", "shipment_id"),
    ("transport_costs", "carrier_id", "carriers", "carrier_id"),
    ("transport_costs", "vehicle_id", "vehicles", "vehicle_id")
]

print("Foreign-key relationships:", len(foreign_keys))

# COMMAND ----------

# MAGIC %md
# MAGIC identify orphan record

# COMMAND ----------

fk_results = []

for child, child_key, parent, parent_key in foreign_keys:

    child_df = spark.table(
        f"{catalog}.{bronze_schema}.{child}"
    )

    parent_df = spark.table(
        f"{catalog}.{bronze_schema}.{parent}"
    )

    child_keys = child_df.select(
        F.upper(F.trim(F.col(child_key))).alias("join_key")
    )

    parent_keys = (
        parent_df.select(
            F.upper(F.trim(F.col(parent_key))).alias("join_key")
        )
        .filter(
            F.col("join_key").isNotNull() &
            (F.col("join_key") != "")
        )
        .distinct()
    )

    valid_child_keys = child_keys.filter(
        F.col("join_key").isNotNull() &
        (F.col("join_key") != "")
    )

    orphan_count = (
        valid_child_keys
        .join(parent_keys, "join_key", "left_anti")
        .count()
    )

    total = child_keys.count()
    missing = total - valid_child_keys.count()

    fk_results.append((
        child,
        child_key,
        parent,
        parent_key,
        total,
        missing,
        orphan_count
    ))

fk_summary = spark.createDataFrame(
    fk_results,
    [
        "child_table",
        "foreign_key",
        "parent_table",
        "parent_key",
        "total_records",
        "missing_references",
        "orphan_records"
    ]
)

display(fk_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC Save report

# COMMAND ----------

quality_tables = {
    "bronze_table_profile": count_summary,
    "bronze_null_profile": null_summary,
    "bronze_duplicate_profile": duplicate_summary,
    "bronze_exact_duplicate_profile": exact_duplicate_summary,
    "bronze_status_profile": status_summary,
    "bronze_foreign_key_profile": fk_summary
}

for table_name, df in quality_tables.items():

    (
        df.withColumn(
            "profile_timestamp",
            F.current_timestamp()
        )
        .write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(
            f"{catalog}.{quality_schema}.{table_name}"
        )
    )

    print(f"{table_name}: Saved successfully")

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN logistics_catalog.quality;

# COMMAND ----------

