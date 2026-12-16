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

orders = basic_cleaning("orders")

orders = convert_types(
    orders,
    {
        "order_date": "DATE",
        "required_delivery_date": "DATE",
        "total_order_value": "DECIMAL(18,2)"
    }
)

orders, fk_rules = validate_foreign_keys(
    orders,
    {
        "customer_id": "customers",
        "warehouse_id": "warehouses"
    }
)

order_rules = fk_rules + [

    ("Invalid order date",
     F.col("order_date").isNull()),

    ("Invalid required delivery date",
     F.col("required_delivery_date").isNull()),

    ("Invalid order date sequence",
     F.col("required_delivery_date") <
     F.col("order_date")),

    ("Invalid order value",
     F.col("total_order_value").isNull() |
     (F.col("total_order_value") < 0)),

    ("Missing shipping city",
     F.col("shipping_city").isNull()),

    ("Invalid order status",
     F.col("order_status").isNull() |
     ~F.col("order_status").isin(
         "Pending",
         "Confirmed",
         "Processing",
         "Shipped",
         "Delivered",
         "Cancelled",
         "Returned",
         "Failed"
     ))
]

validate_and_save(
    orders,
    "orders",
    "order_id",
    order_rules
)

# COMMAND ----------

order_items = basic_cleaning("order_items")

order_items = convert_types(
    order_items,
    {
        "quantity": "INT",
        "unit_price": "DECIMAL(18,2)",
        "discount": "DECIMAL(18,2)",
        "total_item_value": "DECIMAL(18,2)"
    }
)

order_items, fk_rules = validate_foreign_keys(
    order_items,
    {
        "order_id": "orders",
        "product_id": "products",
        "supplier_id": "suppliers"
    }
)

item_rules = fk_rules + [

    ("Invalid quantity",
     F.col("quantity").isNull() |
     (F.col("quantity") <= 0)),

    ("Invalid unit price",
     F.col("unit_price").isNull() |
     (F.col("unit_price") <= 0)),

    ("Invalid discount",
     F.col("discount").isNull() |
     (F.col("discount") < 0) |
     (F.col("discount") >
      F.col("quantity") * F.col("unit_price"))),

    ("Invalid total item value",
     F.col("total_item_value").isNull() |
     (F.col("total_item_value") < 0)),

    ("Item value calculation mismatch",
     F.abs(
         F.col("total_item_value") -
         (
             F.col("quantity") *
             F.col("unit_price") -
             F.col("discount")
         )
     ) > 0.01),

    ("Invalid item status",
     F.col("item_status").isNull() |
     ~F.col("item_status").isin(
         "Pending",
         "Allocated",
         "Shipped",
         "Cancelled"
     ))
]

validate_and_save(
    order_items,
    "order_items",
    "order_item_id",
    item_rules
)

# COMMAND ----------

shipments = basic_cleaning("shipments")

shipments = convert_types(
    shipments,
    {
        "shipment_date": "DATE",
        "expected_delivery_date": "DATE",
        "actual_delivery_date": "DATE",
        "distance_km": "DOUBLE",
        "estimated_transit_hours": "DOUBLE",
        "actual_transit_hours": "DOUBLE",
        "delay_hours": "DOUBLE",
        "is_delayed": "INT"
    }
)

shipments, fk_rules = validate_foreign_keys(
    shipments,
    {
        "order_id": "orders",
        "warehouse_id": "warehouses",
        "carrier_id": "carriers",
        "vehicle_id": "vehicles",
        "supplier_id": "suppliers"
    }
)

shipment_rules = fk_rules + [

    ("Invalid shipment date",
     F.col("shipment_date").isNull()),

    ("Missing expected delivery date",
     F.col("expected_delivery_date").isNull()),

    ("Invalid expected delivery sequence",
     F.col("expected_delivery_date") <
     F.col("shipment_date")),

    ("Invalid actual delivery sequence",
     F.col("actual_delivery_date") <
     F.col("shipment_date")),

    ("Delivered shipment missing actual date",
     (F.col("shipment_status") == "Delivered") &
     F.col("actual_delivery_date").isNull()),

    ("Invalid shipment distance",
     F.col("distance_km").isNull() |
     (F.col("distance_km") <= 0)),

    ("Invalid estimated transit hours",
     F.col("estimated_transit_hours").isNull() |
     (F.col("estimated_transit_hours") <= 0)),

    ("Invalid actual transit hours",
     F.col("actual_transit_hours") < 0),

    ("Invalid delay hours",
     F.col("delay_hours") < 0),

    ("Invalid delay indicator",
     F.col("is_delayed").isNotNull() &
     ~F.col("is_delayed").isin(0, 1)),

    ("Invalid shipment status",
     F.col("shipment_status").isNull() |
     ~F.col("shipment_status").isin(
         "Delivered",
         "In Transit",
         "Failed",
         "Returned"
     )),

    ("Invalid delivery status",
     F.col("delivery_status").isNull() |
     ~F.col("delivery_status").isin(
         "Delivered",
         "Pending",
         "Failed",
         "Returned"
     ))
]

validate_and_save(
    shipments,
    "shipments",
    "shipment_id",
    shipment_rules
)

# COMMAND ----------

events = basic_cleaning("vehicle_events")

events = events.withColumn(
    "event_type",
    F.regexp_replace(
        F.upper(F.col("event_type")),
        r"[\s-]+",
        "_"
    )
)

events = convert_types(
    events,
    {
        "event_timestamp": "TIMESTAMP"
    }
)

events, fk_rules = validate_foreign_keys(
    events,
    {
        "shipment_id": "shipments",
        "vehicle_id": "vehicles"
    }
)

valid_event_types = [
    "SHIPMENT_CREATED",
    "VEHICLE_ASSIGNED",
    "PICKED_UP",
    "VEHICLE_DEPARTED",
    "IN_TRANSIT",
    "ARRIVED_AT_HUB",
    "OUT_FOR_DELIVERY",
    "DELIVERED",
    "VEHICLE_STOPPED",
    "ROUTE_UPDATED",
    "VEHICLE_BREAKDOWN",
    "DELAY_REPORTED",
    "DELIVERY_FAILED",
    "RETURNED"
]

event_rules = fk_rules + [

    ("Invalid event timestamp",
     F.col("event_timestamp").isNull()),

    ("Invalid event type",
     F.col("event_type").isNull() |
     ~F.col("event_type").isin(valid_event_types)),

    ("Invalid event status",
     F.col("event_status").isNull() |
     ~F.col("event_status").isin(
         "Recorded", "Exception"
     )),

    ("Missing event location",
     F.col("location").isNull())
]

validate_and_save(
    events,
    "vehicle_events",
    "event_id",
    event_rules
)

# COMMAND ----------

costs = basic_cleaning("transport_costs")

costs = convert_types(
    costs,
    {
        "distance_km": "DOUBLE",
        "fuel_cost": "DECIMAL(18,2)",
        "toll_cost": "DECIMAL(18,2)",
        "labor_cost": "DECIMAL(18,2)",
        "handling_cost": "DECIMAL(18,2)",
        "additional_cost": "DECIMAL(18,2)",
        "total_transport_cost": "DECIMAL(18,2)",
        "cost_per_km": "DECIMAL(18,2)",
        "cost_recorded_date": "DATE"
    }
)

costs, fk_rules = validate_foreign_keys(
    costs,
    {
        "shipment_id": "shipments",
        "carrier_id": "carriers",
        "vehicle_id": "vehicles"
    }
)

cost_columns = [
    "fuel_cost",
    "toll_cost",
    "labor_cost",
    "handling_cost",
    "additional_cost",
    "total_transport_cost",
    "cost_per_km"
]

cost_rules = fk_rules + [

    ("Invalid distance",
     F.col("distance_km").isNull() |
     (F.col("distance_km") <= 0)),

    ("Invalid cost recorded date",
     F.col("cost_recorded_date").isNull()),

    ("Total transportation cost mismatch",
     F.abs(
         F.col("total_transport_cost") -
         (
             F.col("fuel_cost") +
             F.col("toll_cost") +
             F.col("labor_cost") +
             F.col("handling_cost") +
             F.col("additional_cost")
         )
     ) > 0.01)
]

for column in cost_columns:

    cost_rules.append((
        f"Invalid {column}",
        F.col(column).isNull() |
        (F.col(column) < 0)
    ))

validate_and_save(
    costs,
    "transport_costs",
    "cost_id",
    cost_rules
)

# COMMAND ----------

transaction_cleaning_summary = spark.createDataFrame(
    cleaning_results,
    [
        "table_name",
        "bronze_records",
        "duplicates_removed",
        "rejected_records",
        "silver_records"
    ]
)

transaction_cleaning_summary = (
    transaction_cleaning_summary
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

display(transaction_cleaning_summary)

# COMMAND ----------

(
    transaction_cleaning_summary
    .withColumn(
        "processed_timestamp",
        F.current_timestamp()
    )
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(
        f"{quality}.silver_transaction_cleaning_summary"
    )
)

print("Transactional cleansing summary saved.")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     shipment_id,
# MAGIC     order_id,
# MAGIC     shipment_status,
# MAGIC     _rejection_reason
# MAGIC FROM logistics_catalog.quality.shipments_rejected
# MAGIC LIMIT 20;

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN logistics_catalog.silver;

# COMMAND ----------

