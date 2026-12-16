# Databricks notebook source
from pyspark.sql import functions as F

catalog = "logistics_catalog"

bronze = f"{catalog}.bronze"
silver = f"{catalog}.silver"
quality = f"{catalog}.quality"

metadata_columns = [
    "_source_file",
    "_ingestion_timestamp",
    "_ingestion_date",
    "_ingestion_type"
]

cleaning_results = []

print("Silver layer configuration completed.")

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

        if column == "email":
            df = df.withColumn(
                column,
                F.lower(F.col(column))
            )

    return df

# COMMAND ----------

def validate_and_save(df, table_name, pk, rules):

    source_count = spark.table(
        f"{bronze}.{table_name}"
    ).count()

    business_columns = [
        c for c in df.columns
        if c not in metadata_columns
    ]

    # Remove exact business duplicates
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
    ).drop("_conflicting_key")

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

suppliers = basic_cleaning("suppliers")

suppliers = (
    suppliers
    .withColumn(
        "supplier_rating",
        F.expr("try_cast(supplier_rating AS DOUBLE)")
    )
    .withColumn(
        "contract_start_date",
        F.expr("try_cast(contract_start_date AS DATE)")
    )
    .withColumn(
        "contract_end_date",
        F.expr("try_cast(contract_end_date AS DATE)")
    )
)

supplier_rules = [
    ("Missing supplier name",
     F.col("supplier_name").isNull()),

    ("Invalid supplier rating",
     F.col("supplier_rating").isNull() |
     ~F.col("supplier_rating").between(0, 5)),

    ("Invalid contract dates",
     F.col("contract_start_date").isNull() |
     F.col("contract_end_date").isNull() |
     (F.col("contract_end_date") <
      F.col("contract_start_date"))),

    ("Invalid supplier status",
     F.col("supplier_status").isNull() |
     ~F.col("supplier_status").isin(
         "Active", "Inactive", "Suspended"
     ))
]

validate_and_save(
    suppliers,
    "suppliers",
    "supplier_id",
    supplier_rules
)

# COMMAND ----------

products = basic_cleaning("products")

products = (
    products
    .withColumn(
        "quantity",
        F.expr("try_cast(quantity AS INT)")
    )
    .withColumn(
        "unit_price",
        F.expr("try_cast(unit_price AS DECIMAL(18,2))")
    )
    .withColumn(
        "reorder_level",
        F.expr("try_cast(reorder_level AS INT)")
    )
    .withColumn(
        "safety_stock",
        F.expr("try_cast(safety_stock AS INT)")
    )
)

# Validate supplier reference
valid_suppliers = (
    spark.table(f"{silver}.suppliers")
    .select("supplier_id")
    .withColumn("_valid_supplier", F.lit(True))
)

products = products.join(
    valid_suppliers,
    "supplier_id",
    "left"
)

product_rules = [
    ("Missing product name",
     F.col("product_name").isNull()),

    ("Invalid supplier reference",
     F.col("_valid_supplier").isNull()),

    ("Invalid quantity",
     F.col("quantity").isNull() |
     (F.col("quantity") < 0)),

    ("Invalid unit price",
     F.col("unit_price").isNull() |
     (F.col("unit_price") <= 0)),

    ("Invalid reorder level",
     F.col("reorder_level").isNull() |
     (F.col("reorder_level") < 0)),

    ("Invalid safety stock",
     F.col("safety_stock").isNull() |
     (F.col("safety_stock") < 0)),

    ("Invalid product status",
     F.col("product_status").isNull() |
     ~F.col("product_status").isin(
         "Active", "Discontinued"
     ))
]

validate_and_save(
    products,
    "products",
    "product_id",
    product_rules
)

# COMMAND ----------

warehouses = basic_cleaning("warehouses")

warehouses = warehouses.withColumn(
    "storage_capacity",
    F.expr("try_cast(storage_capacity AS BIGINT)")
)

warehouse_rules = [
    ("Missing warehouse name",
     F.col("warehouse_name").isNull()),

    ("Missing city",
     F.col("city").isNull()),

    ("Invalid storage capacity",
     F.col("storage_capacity").isNull() |
     (F.col("storage_capacity") <= 0)),

    ("Invalid warehouse status",
     F.col("warehouse_status").isNull() |
     ~F.col("warehouse_status").isin(
         "Active", "Inactive"
     ))
]

validate_and_save(
    warehouses,
    "warehouses",
    "warehouse_id",
    warehouse_rules
)

# COMMAND ----------

carriers = basic_cleaning("carriers")

carriers = (
    carriers
    .withColumn(
        "average_delivery_days",
        F.expr("try_cast(average_delivery_days AS INT)")
    )
    .withColumn(
        "service_rating",
        F.expr("try_cast(service_rating AS DOUBLE)")
    )
)

carrier_rules = [
    ("Missing carrier name",
     F.col("carrier_name").isNull()),

    ("Invalid average delivery days",
     F.col("average_delivery_days").isNull() |
     (F.col("average_delivery_days") <= 0)),

    ("Invalid service rating",
     F.col("service_rating").isNull() |
     ~F.col("service_rating").between(0, 5)),

    ("Invalid carrier status",
     F.col("carrier_status").isNull() |
     ~F.col("carrier_status").isin(
         "Active", "Inactive"
     ))
]

validate_and_save(
    carriers,
    "carriers",
    "carrier_id",
    carrier_rules
)

# COMMAND ----------

vehicles = basic_cleaning("vehicles")

vehicles = (
    vehicles
    .withColumn(
        "capacity_kg",
        F.expr("try_cast(capacity_kg AS DOUBLE)")
    )
    .withColumn(
        "vehicle_number",
        F.upper(F.col("vehicle_number"))
    )
)

valid_carriers = (
    spark.table(f"{silver}.carriers")
    .select("carrier_id")
    .withColumn("_valid_carrier", F.lit(True))
)

vehicles = vehicles.join(
    valid_carriers,
    "carrier_id",
    "left"
)

vehicle_rules = [
    ("Invalid carrier reference",
     F.col("_valid_carrier").isNull()),

    ("Missing vehicle number",
     F.col("vehicle_number").isNull()),

    ("Invalid vehicle capacity",
     F.col("capacity_kg").isNull() |
     (F.col("capacity_kg") <= 0)),

    ("Invalid vehicle status",
     F.col("vehicle_status").isNull() |
     ~F.col("vehicle_status").isin(
         "Active", "Inactive", "Maintenance"
     ))
]

validate_and_save(
    vehicles,
    "vehicles",
    "vehicle_id",
    vehicle_rules
)

# COMMAND ----------

customers = basic_cleaning("customers")

customer_rules = [
    ("Missing customer name",
     F.col("customer_name").isNull()),

    ("Invalid email format",
     F.col("email").isNotNull() &
     ~F.col("email").rlike(
         r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
     )),

    ("Invalid postal code",
     F.col("postal_code").isNotNull() &
     ~F.col("postal_code").rlike(r"^[1-9][0-9]{5}$")),

    ("Invalid customer status",
     F.col("customer_status").isNull() |
     ~F.col("customer_status").isin(
         "Active", "Inactive"
     ))
]

validate_and_save(
    customers,
    "customers",
    "customer_id",
    customer_rules
)

# COMMAND ----------

helper_columns = {
    "products": "_valid_supplier",
    "vehicles": "_valid_carrier"
}

for table_name, column in helper_columns.items():

    spark.sql(f"""
        ALTER TABLE {silver}.{table_name}
        SET TBLPROPERTIES (
            'delta.columnMapping.mode' = 'name'
        )
    """)

    spark.sql(f"""
        ALTER TABLE {silver}.{table_name}
        DROP COLUMN {column}
    """)

    print(f"Helper column removed from {table_name}")

# COMMAND ----------

master_cleaning_summary = spark.createDataFrame(
    cleaning_results,
    [
        "table_name",
        "bronze_records",
        "duplicates_removed",
        "rejected_records",
        "silver_records"
    ]
)

master_cleaning_summary = (
    master_cleaning_summary.withColumn(
        "retention_percentage",
        F.round(
            F.col("silver_records") /
            F.col("bronze_records") * 100,
            2
        )
    )
)

display(master_cleaning_summary)

# COMMAND ----------

(
    master_cleaning_summary
    .withColumn(
        "processed_timestamp",
        F.current_timestamp()
    )
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.silver_master_cleaning_summary"
    )
)

print("Master data cleansing report saved.")

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN logistics_catalog.silver;

# COMMAND ----------

