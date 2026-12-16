# Databricks notebook source
from pyspark.sql import functions as F

catalog = "logistics_catalog"

bronze = f"{catalog}.bronze"
silver = f"{catalog}.silver"
quality = f"{catalog}.quality"

cleaning_results = []

# COMMAND ----------

metadata_columns = [
    "_source_file",
    "_ingestion_timestamp",
    "_ingestion_date",
    "_ingestion_type"
]

# COMMAND ----------

def basic_cleaning(table_name):

    df = spark.table(f"{bronze}.{table_name}")

    for column, dtype in df.dtypes:

        if column in metadata_columns:
            continue

        if dtype == "string":
            df = df.withColumn(
                column,
                F.when(
                    F.trim(F.col(column)) == "",
                    F.lit(None)
                ).otherwise(F.trim(F.col(column)))
            )

        if column.endswith("_id"):
            df = df.withColumn(
                column,
                F.upper(F.col(column))
            )

        if column.endswith("_status"):
            df = df.withColumn(
                column,
                F.initcap(F.col(column))
            )

    return df

# COMMAND ----------

def convert_types(df, column_types):

    for column, dtype in column_types.items():

        df = df.withColumn(
            column,
            F.expr(f"try_cast(`{column}` AS {dtype})")
        )

    return df

# COMMAND ----------

def validate_foreign_keys(df, relationships):

    rules = []

    for column, parent_table in relationships.items():

        flag = f"_valid_{column}"

        parent = (
            spark.table(f"{silver}.{parent_table}")
            .select(column)
            .distinct()
            .withColumn(flag, F.lit(True))
        )

        df = df.join(parent, column, "left")

        rules.append((
            f"Invalid or missing {column}",
            F.col(flag).isNull()
        ))

    return df, rules

# COMMAND ----------

def validate_and_save(df, table_name, pk, rules):

    source_count = spark.table(
        f"{bronze}.{table_name}"
    ).count()

    business_columns = [
        c for c in df.columns
        if c not in metadata_columns
        and not c.startswith("_valid_")
    ]

    # Remove duplicate standardized records
    df = df.dropDuplicates(business_columns)

    deduplicated_count = df.count()

    # Identify conflicting primary keys
    conflicting_keys = (
        df.filter(F.col(pk).isNotNull())
        .groupBy(pk)
        .count()
        .filter(F.col("count") > 1)
        .select(pk)
        .withColumn("_conflicting_key", F.lit(True))
    )

    df = df.join(conflicting_keys, pk, "left")

    # Record rejection reasons
    df = df.withColumn(
        "_rejection_reason",
        F.concat_ws(
            "; ",
            F.when(
                F.col(pk).isNull(),
                F.lit("Missing primary key")
            ),
            F.when(
                F.col("_conflicting_key") == True,
                F.lit("Conflicting primary key")
            ),
            *[
                F.when(
                    F.coalesce(condition, F.lit(False)),
                    F.lit(reason)
                )
                for reason, condition in rules
            ]
        )
    )

    # Remove temporary validation columns
    helper_columns = [
        c for c in df.columns
        if c.startswith("_valid_")
        or c == "_conflicting_key"
    ]

    df = df.drop(*helper_columns)

    # Separate valid and rejected records
    valid_df = (
        df.filter(F.col("_rejection_reason") == "")
        .drop("_rejection_reason")
        .withColumn(
            "_silver_processed_timestamp",
            F.current_timestamp()
        )
    )

    rejected_df = (
        df.filter(F.col("_rejection_reason") != "")
        .withColumn(
            "_rejected_timestamp",
            F.current_timestamp()
        )
    )

    valid_count = valid_df.count()
    rejected_count = rejected_df.count()

    # Save valid records
    (
        valid_df.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(f"{silver}.{table_name}")
    )

    # Save rejected records
    (
        rejected_df.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(f"{quality}.{table_name}_rejected")
    )

    cleaning_results.append((
        table_name,
        source_count,
        source_count - deduplicated_count,
        rejected_count,
        valid_count
    ))

    print(f"Table: {table_name}")
    print(f"Bronze records: {source_count}")
    print(f"Duplicates removed: {source_count - deduplicated_count}")
    print(f"Rejected records: {rejected_count}")
    print(f"Silver records: {valid_count}")

# COMMAND ----------

spark.table(f"{bronze}.inventory").printSchema()

spark.table(
    f"{bronze}.inventory_daily_snapshots"
).printSchema()

# COMMAND ----------

inventory = basic_cleaning("inventory")

inventory_types = {
    "quantity_on_hand": "INT",
    "available_quantity": "INT",
    "reserved_quantity": "INT",
    "damaged_quantity": "INT",
    "reorder_level": "INT",
    "safety_stock": "INT",
    "stock_quantity": "INT",
    "last_updated": "TIMESTAMP",
    "last_updated_date": "DATE",
    "last_restock_date": "DATE",
    "unit_cost": "DECIMAL(18,2)",
    "inventory_value": "DECIMAL(18,2)"
}

# Convert only columns present in the dataset
inventory = convert_types(
    inventory,
    {
        c: dtype
        for c, dtype in inventory_types.items()
        if c in inventory.columns
    }
)

inventory.printSchema()

# COMMAND ----------

inventory, fk_rules = validate_foreign_keys(
    inventory,
    {
        "warehouse_id": "warehouses",
        "product_id": "products"
    }
)

inventory_rules = fk_rules.copy()

quantity_columns = [
    "quantity_on_hand",
    "available_quantity",
    "reserved_quantity",
    "damaged_quantity",
    "stock_quantity",
    "reorder_level",
    "safety_stock"
]

for column in quantity_columns:

    if column in inventory.columns:

        inventory_rules.append((
            f"Invalid {column}",
            F.col(column).isNull() |
            (F.col(column) < 0)
        ))

# Available stock cannot exceed total stock
if {"available_quantity", "quantity_on_hand"}.issubset(
    inventory.columns
):

    inventory_rules.append((
        "Available quantity exceeds total stock",
        F.col("available_quantity") >
        F.col("quantity_on_hand")
    ))

# Reserved stock cannot exceed total stock
if {"reserved_quantity", "quantity_on_hand"}.issubset(
    inventory.columns
):

    inventory_rules.append((
        "Reserved quantity exceeds total stock",
        F.col("reserved_quantity") >
        F.col("quantity_on_hand")
    ))

validate_and_save(
    inventory,
    "inventory",
    "inventory_id",
    inventory_rules
)

# COMMAND ----------

snapshots = basic_cleaning(
    "inventory_daily_snapshots"
)

snapshot_types = {
    "snapshot_date": "DATE",
    "opening_stock": "INT",
    "closing_stock": "INT",
    "received_quantity": "INT",
    "dispatched_quantity": "INT",
    "inbound_quantity": "INT",
    "outbound_quantity": "INT",
    "damaged_quantity": "INT",
    "reserved_quantity": "INT",
    "available_quantity": "INT",
    "quantity_on_hand": "INT",
    "stock_quantity": "INT",
    "demand_quantity": "INT",
    "reorder_level": "INT",
    "safety_stock": "INT",
    "inventory_value": "DECIMAL(18,2)"
}

snapshots = convert_types(
    snapshots,
    {
        c: dtype
        for c, dtype in snapshot_types.items()
        if c in snapshots.columns
    }
)

snapshots.printSchema()

# COMMAND ----------

# Reload fresh data to avoid duplicate helper columns
snapshots = basic_cleaning("inventory_daily_snapshots")

snapshots = convert_types(
    snapshots,
    {
        "snapshot_date": "DATE",
        "opening_stock": "INT",
        "received_qty": "INT",
        "dispatched_qty": "INT",
        "reserved_qty": "INT",
        "closing_stock": "INT",
        "damaged_qty": "INT",
        "inventory_value": "DECIMAL(18,2)"
    }
)

# Validate foreign keys
snapshots, fk_rules = validate_foreign_keys(
    snapshots,
    {
        "warehouse_id": "warehouses",
        "product_id": "products"
    }
)

snapshot_rules = fk_rules.copy()

quantity_columns = [
    "opening_stock",
    "received_qty",
    "dispatched_qty",
    "reserved_qty",
    "closing_stock",
    "damaged_qty"
]

for column in quantity_columns:

    snapshot_rules.append((
        f"Invalid {column}",
        F.col(column).isNull() |
        (F.col(column) < 0)
    ))

snapshot_rules.extend([

    ("Invalid snapshot date",
     F.col("snapshot_date").isNull()),

    ("Future snapshot date",
     F.col("snapshot_date") > F.current_date()),

    ("Invalid inventory value",
     F.col("inventory_value").isNull() |
     (F.col("inventory_value") < 0)),

    ("Reserved quantity exceeds closing stock",
     F.col("reserved_qty") > F.col("closing_stock"))

])

# Prevent duplicate entries in the cleaning summary
cleaning_results = [
    row for row in cleaning_results
    if row[0] != "inventory_daily_snapshots"
]

validate_and_save(
    snapshots,
    "inventory_daily_snapshots",
    "snapshot_id",
    snapshot_rules
)

# COMMAND ----------

snapshot_df = spark.table(
    f"{silver}.inventory_daily_snapshots"
)

balance_check = (
    snapshot_df
    .withColumn(
        "expected_without_damage",
        F.col("opening_stock") +
        F.col("received_qty") -
        F.col("dispatched_qty")
    )
    .withColumn(
        "expected_with_damage",
        F.col("opening_stock") +
        F.col("received_qty") -
        F.col("dispatched_qty") -
        F.col("damaged_qty")
    )
    .withColumn(
        "difference_without_damage",
        F.col("closing_stock") -
        F.col("expected_without_damage")
    )
    .withColumn(
        "difference_with_damage",
        F.col("closing_stock") -
        F.col("expected_with_damage")
    )
)

display(
    balance_check.agg(
        F.count("*").alias("total_snapshots"),

        F.count(
            F.when(
                F.col("difference_without_damage") == 0,
                1
            )
        ).alias("matches_without_damage"),

        F.count(
            F.when(
                F.col("difference_with_damage") == 0,
                1
            )
        ).alias("matches_with_damage")
    )
)

# COMMAND ----------

balance_issues = balance_check.filter(
    (F.col("difference_without_damage") != 0) &
    (F.col("difference_with_damage") != 0)
)

display(balance_issues)

(
    balance_issues.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.inventory_balance_issues"
    )
)

print("Balance discrepancies:", balance_issues.count())

# COMMAND ----------

inventory_cleaning_summary = spark.createDataFrame(
    cleaning_results,
    [
        "table_name",
        "bronze_records",
        "duplicates_removed",
        "rejected_records",
        "silver_records"
    ]
)

inventory_cleaning_summary = (
    inventory_cleaning_summary
    .withColumn(
        "retention_percentage",
        F.round(
            F.col("silver_records") /
            F.col("bronze_records") * 100,
            2
        )
    )
    .withColumn(
        "reconciliation_status",
        F.when(
            F.col("bronze_records") ==
            (
                F.col("duplicates_removed") +
                F.col("rejected_records") +
                F.col("silver_records")
            ),
            "PASS"
        ).otherwise("FAIL")
    )
)

display(inventory_cleaning_summary)

# COMMAND ----------

(
    inventory_cleaning_summary
    .withColumn(
        "processed_timestamp",
        F.current_timestamp()
    )
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.silver_inventory_cleaning_summary"
    )
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN logistics_catalog.silver;

# COMMAND ----------

master_summary = spark.table(
    f"{quality}.silver_master_cleaning_summary"
)

transaction_summary = spark.table(
    f"{quality}.silver_transaction_cleaning_summary"
)

inventory_summary = spark.table(
    f"{quality}.silver_inventory_cleaning_summary"
)

final_summary = (
    master_summary
    .unionByName(
        transaction_summary,
        allowMissingColumns=True
    )
    .unionByName(
        inventory_summary,
        allowMissingColumns=True
    )
    .withColumn(
        "reconciliation_status",
        F.when(
            F.col("bronze_records") ==
            (
                F.col("duplicates_removed") +
                F.col("rejected_records") +
                F.col("silver_records")
            ),
            "PASS"
        ).otherwise("FAIL")
    )
)

display(final_summary)

# COMMAND ----------

overall_summary = final_summary.agg(

    F.count("*").alias("total_datasets"),

    F.sum("bronze_records").alias(
        "total_bronze_records"
    ),

    F.sum("duplicates_removed").alias(
        "total_duplicates_removed"
    ),

    F.sum("rejected_records").alias(
        "total_rejected_records"
    ),

    F.sum("silver_records").alias(
        "total_silver_records"
    )
)

overall_summary = overall_summary.withColumn(
    "overall_retention_percentage",
    F.round(
        F.col("total_silver_records") /
        F.col("total_bronze_records") * 100,
        2
    )
)

display(overall_summary)

# COMMAND ----------

(
    final_summary.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.silver_complete_cleaning_summary"
    )
)

(
    overall_summary.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.silver_overall_quality_metrics"
    )
)

# COMMAND ----------

