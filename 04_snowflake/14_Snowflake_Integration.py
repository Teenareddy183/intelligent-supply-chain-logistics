# Databricks notebook source
# MAGIC %pip install snowflake-connector-python[pandas]

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import snowflake.connector

from snowflake.connector.pandas_tools import write_pandas

print("Snowflake connector imported successfully")

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SHOW CATALOGS;

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SHOW TABLES IN logistics_catalog.silver;

# COMMAND ----------

CATALOG = "logistics_catalog"

silver_tables = [
    "carriers",
    "customers",
    "inventory",
    "inventory_daily_snapshots",
    "order_items",
    "orders",
    "products",
    "shipments",
    "suppliers",
    "transport_costs",
    "vehicle_events",
    "vehicles",
    "warehouses"
]

records = []

for table in silver_tables:
    count = spark.table(
        f"{CATALOG}.silver.{table}"
    ).count()

    records.append((table, count))

silver_counts = spark.createDataFrame(
    records,
    ["table_name", "record_count"]
)

display(silver_counts)

# COMMAND ----------

from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization

private_key = rsa.generate_private_key(
    public_exponent=65537,
    key_size=2048
)

public_key = private_key.public_key()

public_key_pem = public_key.public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo
)

public_key_clean = "".join(
    public_key_pem.decode("utf-8").splitlines()[1:-1]
)

print(public_key_clean)

# COMMAND ----------

import hashlib
import base64

public_key_der = private_key.public_key().public_bytes(
    encoding=serialization.Encoding.DER,
    format=serialization.PublicFormat.SubjectPublicKeyInfo
)

fingerprint = "SHA256:" + base64.b64encode(
    hashlib.sha256(public_key_der).digest()
).decode("utf-8")

expected_fingerprint = "SHA256:+6CWU52qaNifJj3PKbZiZ6N2e93A+uUaqZEuD6seRiw="

print("Databricks fingerprint:", fingerprint)
print("Keys match:", fingerprint == expected_fingerprint)

# COMMAND ----------

import snowflake.connector

private_key_bytes = private_key.private_bytes(
    encoding=serialization.Encoding.DER,
    format=serialization.PrivateFormat.PKCS8,
    encryption_algorithm=serialization.NoEncryption()
)

conn = snowflake.connector.connect(
    account="YVNAFLM-FJ24676",
    user="YAKSHITHA.TRAINING@GMAIL.COM",
    private_key=private_key_bytes,
    authenticator="SNOWFLAKE_JWT",
    warehouse="LOGISTICS_WH",
    database="LOGISTICS_DWH",
    schema="STAGING",
    role="SYSADMIN",
    login_timeout=30,
    enable_server_session_keep_alive_auto_detection=False
)

print("Snowflake connection established successfully!")

# COMMAND ----------

cursor = conn.cursor()

cursor.execute("""
    SELECT
        CURRENT_USER(),
        CURRENT_ROLE(),
        CURRENT_DATABASE(),
        CURRENT_SCHEMA(),
        CURRENT_WAREHOUSE()
""")

result = cursor.fetchone()

print("User      :", result[0])
print("Role      :", result[1])
print("Database  :", result[2])
print("Schema    :", result[3])
print("Warehouse :", result[4])

cursor.close()

# COMMAND ----------

CATALOG = "logistics_catalog"

suppliers_df = spark.table(
    f"{CATALOG}.silver.suppliers"
)

display(suppliers_df)

print("Total Silver supplier records:", suppliers_df.count())

# COMMAND ----------

suppliers_pdf = suppliers_df.toPandas()

# Standardize column names for Snowflake
suppliers_pdf.columns = suppliers_pdf.columns.str.upper()

print("Total records:", len(suppliers_pdf))
print("Columns:", suppliers_pdf.columns.tolist())

display(suppliers_pdf.head())

# COMMAND ----------

from snowflake.connector.pandas_tools import write_pandas

# toPandas() attaches Spark plan metrics to df.attrs, which breaks parquet serialization
suppliers_pdf.attrs = {}

success, nchunks, nrows, output = write_pandas(
    conn=conn,
    df=suppliers_pdf,
    table_name="STG_SUPPLIERS",
    database="LOGISTICS_DWH",
    schema="STAGING",
    auto_create_table=True,
    overwrite=True,
    use_logical_type=True
)

print("Load successful:", success)
print("Number of chunks:", nchunks)
print("Records transferred:", nrows)

# COMMAND ----------

source_count = suppliers_df.count()

with conn.cursor() as cursor:
    cursor.execute("""
        SELECT COUNT(*)
        FROM LOGISTICS_DWH.STAGING.STG_SUPPLIERS
    """)

    target_count = cursor.fetchone()[0]

print("Databricks Silver count :", source_count)
print("Snowflake Staging count :", target_count)
print("Difference              :", source_count - target_count)

if source_count == target_count:
    print("Validation PASSED")
else:
    print("Validation FAILED")

# COMMAND ----------

CATALOG = "logistics_catalog"
SOURCE_SCHEMA = "silver"

SF_DATABASE = "LOGISTICS_DWH"
SF_SCHEMA = "STAGING"

table_mapping = {
    "suppliers": "STG_SUPPLIERS",
    "products": "STG_PRODUCTS",
    "warehouses": "STG_WAREHOUSES",
    "carriers": "STG_CARRIERS",
    "vehicles": "STG_VEHICLES",
    "customers": "STG_CUSTOMERS",
    "orders": "STG_ORDERS",
    "order_items": "STG_ORDER_ITEMS",
    "shipments": "STG_SHIPMENTS",
    "vehicle_events": "STG_VEHICLE_EVENTS",
    "inventory": "STG_INVENTORY",
    "inventory_daily_snapshots": "STG_INVENTORY_DAILY_SNAPSHOTS",
    "transport_costs": "STG_TRANSPORT_COSTS"
}

print("Total tables to transfer:", len(table_mapping))

# COMMAND ----------

from snowflake.connector.pandas_tools import write_pandas
from datetime import datetime, timezone
import time

audit_records = []

def transfer_table(source_table, target_table):

    start_time = time.time()

    source_count = None
    target_count = None
    loaded_count = None

    try:
        # Read Databricks Silver table
        source_df = spark.table(
            f"{CATALOG}.{SOURCE_SCHEMA}.{source_table}"
        )

        # Convert to Pandas
        pdf = source_df.toPandas()

        source_count = len(pdf)

        # Standardize column names
        pdf.columns = pdf.columns.str.upper()

        # Load into Snowflake
        success, nchunks, loaded_count, output = write_pandas(
            conn=conn,
            df=pdf,
            table_name=target_table,
            database=SF_DATABASE,
            schema=SF_SCHEMA,
            auto_create_table=True,
            overwrite=True,
            use_logical_type=True,
            chunk_size=10000
        )

        # Validate Snowflake record count
        with conn.cursor() as cursor:
            cursor.execute(f"""
                SELECT COUNT(*)
                FROM {SF_DATABASE}.{SF_SCHEMA}.{target_table}
            """)

            target_count = cursor.fetchone()[0]

        status = (
            "SUCCESS"
            if success and source_count == loaded_count == target_count
            else "FAILED"
        )

        error_message = (
            "" if status == "SUCCESS"
            else "Load unsuccessful or record count mismatch"
        )

    except Exception as e:

        status = "FAILED"
        error_message = str(e)

    duration = round(time.time() - start_time, 2)

    audit_records.append({
        "SOURCE_TABLE": source_table,
        "TARGET_TABLE": target_table,
        "SOURCE_COUNT": source_count,
        "LOADED_COUNT": loaded_count,
        "TARGET_COUNT": target_count,
        "STATUS": status,
        "DURATION_SECONDS": duration,
        "LOAD_TIMESTAMP": datetime.now(timezone.utc),
        "ERROR_MESSAGE": error_message
    })

    print(
        f"{source_table} -> {target_table} | "
        f"Source: {source_count} | "
        f"Target: {target_count} | "
        f"Status: {status} | "
        f"Time: {duration}s"
    )

# COMMAND ----------

audit_records.clear()

for source_table, target_table in table_mapping.items():

    transfer_table(source_table, target_table)

print("\nAll table transfer attempts completed.")

# COMMAND ----------

import pandas as pd

audit_pdf = pd.DataFrame(audit_records)

display(
    audit_pdf[
        audit_pdf["STATUS"] == "FAILED"
    ][["SOURCE_TABLE", "ERROR_MESSAGE"]]
)

# COMMAND ----------

with conn.cursor() as cursor:
    cursor.execute("SELECT CURRENT_DATABASE(), CURRENT_SCHEMA()")
    print(cursor.fetchone())

# COMMAND ----------

import pandas as pd

df = spark.table("logistics_catalog.silver.products")

rows = df.collect()

products_pdf = pd.DataFrame(
    [row.asDict(recursive=True) for row in rows],
    columns=df.columns
)

products_pdf.columns = products_pdf.columns.str.upper()

print("Records:", len(products_pdf))
print("Columns:", products_pdf.columns.tolist())

# COMMAND ----------

from snowflake.connector.pandas_tools import write_pandas

success, nchunks, nrows, output = write_pandas(
    conn=conn,
    df=products_pdf,
    table_name="STG_PRODUCTS",
    database="LOGISTICS_DWH",
    schema="STAGING",
    auto_create_table=True,
    overwrite=True,
    use_logical_type=True
)

print("Load successful:", success)
print("Records transferred:", nrows)

# COMMAND ----------

CATALOG = "logistics_catalog"
SF_DATABASE = "LOGISTICS_DWH"
SF_SCHEMA = "STAGING"

remaining_tables = [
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

print("Remaining tables:", len(remaining_tables))

# COMMAND ----------

import pandas as pd
import time

from datetime import datetime, timezone
from snowflake.connector.pandas_tools import write_pandas

audit_records = []

for table in remaining_tables:

    target_table = f"STG_{table.upper()}"
    start_time = time.time()

    source_count = None
    loaded_count = None
    target_count = None
    status = "FAILED"
    error_message = ""

    print(f"\nProcessing: {table}")

    try:

        # 1. Read Silver table
        df = spark.table(
            f"{CATALOG}.silver.{table}"
        )

        # 2. Collect Spark records
        rows = df.collect()

        # 3. Convert into Pandas DataFrame
        pdf = pd.DataFrame(
            [row.asDict(recursive=True) for row in rows],
            columns=df.columns
        )

        # 4. Standardize column names
        pdf.columns = pdf.columns.str.upper()

        source_count = len(pdf)

        print("Source records:", source_count)

        # 5. Load into Snowflake
        success, nchunks, loaded_count, output = write_pandas(
            conn=conn,
            df=pdf,
            table_name=target_table,
            database=SF_DATABASE,
            schema=SF_SCHEMA,
            auto_create_table=True,
            overwrite=True,
            use_logical_type=True
        )

        # 6. Validate Snowflake record count
        with conn.cursor() as cursor:

            cursor.execute(f"""
                SELECT COUNT(*)
                FROM {SF_DATABASE}.{SF_SCHEMA}.{target_table}
            """)

            target_count = cursor.fetchone()[0]

        # 7. Validate transfer
        if success and source_count == loaded_count == target_count:

            status = "SUCCESS"

        else:

            error_message = "Load failed or record count mismatch"
            print("COPY output:", output)

    except Exception as e:

        error_message = str(e)
        print("ACTUAL ERROR:", error_message)

    # 8. Record audit details
    audit_records.append({
        "SOURCE_TABLE": table,
        "TARGET_TABLE": target_table,
        "SOURCE_COUNT": source_count,
        "LOADED_COUNT": loaded_count,
        "TARGET_COUNT": target_count,
        "STATUS": status,
        "DURATION_SECONDS": round(time.time() - start_time, 2),
        "LOAD_TIMESTAMP": datetime.now(timezone.utc),
        "ERROR_MESSAGE": error_message
    })

    print("Records loaded:", loaded_count)
    print("Snowflake records:", target_count)
    print("Status:", status)
    print("-" * 60)

print("\nAll remaining table transfer attempts completed.")

# COMMAND ----------

import pandas as pd
from datetime import datetime, timezone

all_tables = [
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

validation_records = []

for table in all_tables:

    source_count = spark.table(
        f"logistics_catalog.silver.{table}"
    ).count()

    with conn.cursor() as cursor:

        cursor.execute(f"""
            SELECT COUNT(*)
            FROM LOGISTICS_DWH.STAGING.STG_{table.upper()}
        """)

        target_count = cursor.fetchone()[0]

    validation_records.append({
        "SOURCE_TABLE": table,
        "TARGET_TABLE": f"STG_{table.upper()}",
        "SOURCE_COUNT": source_count,
        "TARGET_COUNT": target_count,
        "DIFFERENCE": source_count - target_count,
        "STATUS": "PASSED" if source_count == target_count else "FAILED",
        "VALIDATION_TIMESTAMP": datetime.now(timezone.utc)
    })

validation_pdf = pd.DataFrame(validation_records)

display(validation_pdf)

# COMMAND ----------

from snowflake.connector.pandas_tools import write_pandas

success, chunks, rows, output = write_pandas(
    conn=conn,
    df=validation_pdf,
    table_name="STAGING_RECONCILIATION",
    database="LOGISTICS_DWH",
    schema="AUDIT",
    auto_create_table=True,
    overwrite=False,
    use_logical_type=True
)

print("Validation report stored:", success)
print("Audit records inserted:", rows)

# COMMAND ----------

