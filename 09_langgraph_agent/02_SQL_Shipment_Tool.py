# Databricks notebook source
import json
import pandas as pd

from pyspark.sql import functions as F

CATALOG = "logistics_catalog"
SILVER = f"{CATALOG}.silver"

print("SQL tool environment initialized")

# COMMAND ----------

shipments = spark.table(f"{SILVER}.shipments")
orders = spark.table(f"{SILVER}.orders")
suppliers = spark.table(f"{SILVER}.suppliers")
carriers = spark.table(f"{SILVER}.carriers")
vehicles = spark.table(f"{SILVER}.vehicles")
warehouses = spark.table(f"{SILVER}.warehouses")
vehicle_events = spark.table(f"{SILVER}.vehicle_events")

print("All required tables loaded successfully")

# COMMAND ----------

tables = {

    "shipments": shipments,
    "orders": orders,
    "suppliers": suppliers,
    "carriers": carriers,
    "vehicles": vehicles,
    "warehouses": warehouses,
    "vehicle_events": vehicle_events
}

for name, dataframe in tables.items():

    print("=" * 60)
    print("Table:", name)
    print("Columns:", dataframe.columns)

# COMMAND ----------

display(

    shipments.select(

        "shipment_id",
        "shipment_status",
        "shipment_date",
        "expected_delivery_date"

    ).filter(

        F.col("shipment_status") == "In Transit"

    ).limit(10)
)

# COMMAND ----------

sample_shipment = shipments.filter(
    F.col("shipment_status") == "In Transit"
).orderBy("shipment_id").first()

assert sample_shipment is not None, "No active shipments found"

TEST_SHIPMENT_ID = sample_shipment["shipment_id"]

print("Test shipment ID:", TEST_SHIPMENT_ID)

# COMMAND ----------

def select_available(dataframe, columns):

    available = [

        column for column in columns

        if column in dataframe.columns
    ]

    return dataframe.select(*available)


shipment_base = select_available(

    shipments,

    [
        "shipment_id",
        "order_id",
        "supplier_id",
        "warehouse_id",
        "carrier_id",
        "vehicle_id",
        "shipment_status",
        "shipment_date",
        "expected_delivery_date",
        "actual_delivery_date",
        "origin_city",
        "destination_city",
        "origin_region",
        "destination_region",
        "distance_km",
        "estimated_transit_hours",
        "shipping_priority",
        "delivery_type",
        "is_delayed",
        "delay_hours"
    ]
)

order_details = select_available(

    orders,

    [
        "order_id",
        "order_date",
        "required_delivery_date",
        "order_priority",
        "total_order_value"
    ]
)

supplier_details = select_available(

    suppliers,

    [
        "supplier_id",
        "supplier_name",
        "supplier_type",
        "supplier_region"
    ]
)

carrier_details = select_available(

    carriers,

    [
        "carrier_id",
        "carrier_name",
        "carrier_type",
        "carrier_service_region"
    ]
)

vehicle_details = select_available(

    vehicles,

    [
        "vehicle_id",
        "vehicle_type",
        "fuel_type",
        "capacity_kg"
    ]
)

warehouse_details = select_available(

    warehouses,

    [
        "warehouse_id",
        "warehouse_name",
        "warehouse_capacity"
    ]
)

shipment_details_df = (

    shipment_base

    .join(order_details, "order_id", "left")

    .join(supplier_details, "supplier_id", "left")

    .join(carrier_details, "carrier_id", "left")

    .join(vehicle_details, "vehicle_id", "left")

    .join(warehouse_details, "warehouse_id", "left")
)

print("Consolidated shipment dataset created")

# COMMAND ----------

def get_shipment_details(shipment_id: str) -> dict:

    shipment_id = shipment_id.strip().upper()

    if not shipment_id:
        return {
            "status": "INVALID_INPUT",
            "message": "Shipment ID is required"
        }

    records = shipment_details_df.filter(
        F.col("shipment_id") == shipment_id
    ).limit(2).collect()

    if not records:
        return {
            "status": "NOT_FOUND",
            "shipment_id": shipment_id,
            "message": "Shipment does not exist"
        }

    if len(records) > 1:
        return {
            "status": "DATA_QUALITY_ERROR",
            "shipment_id": shipment_id,
            "message": "Duplicate shipment records found"
        }

    return {
        "status": "SUCCESS",
        "shipment_id": shipment_id,
        "shipment_details": records[0].asDict(
            recursive=True
        )
    }

print("Shipment details function defined successfully")
print("Function available:", callable(get_shipment_details))

# COMMAND ----------

print("F:", "F" in globals())
print("shipments:", "shipments" in globals())
print("shipment_details_df:", "shipment_details_df" in globals())
print("get_shipment_details:", "get_shipment_details" in globals())
print("TEST_SHIPMENT_ID:", "TEST_SHIPMENT_ID" in globals())

# COMMAND ----------

import json
from pyspark.sql import functions as F

sample_shipment = (
    spark.table("logistics_catalog.silver.shipments")
    .filter(F.col("shipment_status") == "In Transit")
    .select("shipment_id")
    .orderBy("shipment_id")
    .first()
)

assert sample_shipment is not None, "No active shipments found"

TEST_SHIPMENT_ID = sample_shipment["shipment_id"]

print("Test shipment ID:", TEST_SHIPMENT_ID)

result = get_shipment_details(TEST_SHIPMENT_ID)

print(json.dumps(result, indent=4, default=str))

# COMMAND ----------

result = get_shipment_details(
    "SHP01969"
)

print(
    json.dumps(
        result,
        indent=4,
        default=str
    )
)

# COMMAND ----------

def get_active_shipments(limit: int = 10) -> dict:

    limit = max(1, min(int(limit), 100))

    active_df = shipment_details_df.filter(

        F.col("shipment_status") == "In Transit"
    )

    total_active = active_df.count()

    records = active_df.select(

        "shipment_id",
        "shipment_status",
        "shipment_date",
        "expected_delivery_date",
        "carrier_id",
        "shipping_priority",
        "origin_region",
        "destination_region"

    ).orderBy(

        F.col("expected_delivery_date").asc_nulls_last(),
        F.col("shipment_id")

    ).limit(limit).collect()

    return {

        "status": "SUCCESS",

        "total_active_shipments": total_active,

        "returned_shipments": len(records),

        "shipments": [

            row.asDict(recursive=True)

            for row in records
        ]
    }

# COMMAND ----------

active_result = get_active_shipments(
    limit=5
)

print(

    json.dumps(
        active_result,
        indent=4,
        default=str
    )
)

# COMMAND ----------

vehicle_events.printSchema()

display(vehicle_events.limit(5))

# COMMAND ----------

def get_shipment_tracking(
    shipment_id: str,
    limit: int = 10
) -> dict:

    shipment_id = shipment_id.strip().upper()

    limit = max(1, min(int(limit), 100))

    shipment_result = get_shipment_details(
        shipment_id
    )

    if shipment_result["status"] != "SUCCESS":

        return shipment_result

    if "shipment_id" not in vehicle_events.columns:

        return {

            "status": "SCHEMA_REVIEW_REQUIRED",

            "message": (
                "Vehicle events do not contain "
                "a shipment_id column"
            )
        }

    events = vehicle_events.filter(

        F.col("shipment_id") == shipment_id
    )

    timestamp_column = next(

        (

            column for column in [

                "event_timestamp",
                "event_time",
                "event_datetime"

            ]

            if column in events.columns
        ),

        None
    )

    if timestamp_column is None:

        return {

            "status": "SCHEMA_REVIEW_REQUIRED",

            "message": "Event timestamp column not identified"
        }

    total_events = events.count()

    records = events.orderBy(

        F.col(timestamp_column).desc_nulls_last()

    ).limit(limit).collect()

    return {

        "status": "SUCCESS",

        "shipment_id": shipment_id,

        "total_tracking_events": total_events,

        "returned_events": len(records),

        "tracking_events": [

            row.asDict(recursive=True)

            for row in records
        ]
    }

# COMMAND ----------

tracking_result = get_shipment_tracking(

    TEST_SHIPMENT_ID,

    limit=5
)

print(

    json.dumps(

        tracking_result,

        indent=4,

        default=str
    )
)

# COMMAND ----------

def get_shipment_status_summary() -> dict:

    records = shipments.groupBy(

        "shipment_status"

    ).count().orderBy(

        F.col("count").desc()

    ).collect()

    return {

        "status": "SUCCESS",

        "total_shipments": sum(

            row["count"] for row in records
        ),

        "status_distribution": [

            row.asDict(recursive=True)

            for row in records
        ]
    }

# COMMAND ----------

summary_result = get_shipment_status_summary()

print(

    json.dumps(

        summary_result,

        indent=4,

        default=str
    )
)

# COMMAND ----------

# MAGIC %pip install langgraph langchain-core langchain-openai databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

from langchain_core.tools import tool

print("LangChain tool decorator imported")

# COMMAND ----------

@tool
def shipment_details_tool(shipment_id: str) -> str:
    """Retrieve shipment details using a shipment ID."""

    return json.dumps(

        get_shipment_details(shipment_id),

        default=str
    )


@tool
def active_shipments_tool(limit: int = 10) -> str:
    """Retrieve currently active In Transit shipments."""

    return json.dumps(

        get_active_shipments(limit),

        default=str
    )


@tool
def shipment_tracking_tool(
    shipment_id: str,
    limit: int = 10
) -> str:
    """Retrieve recent recorded tracking events for a shipment."""

    return json.dumps(

        get_shipment_tracking(shipment_id, limit),

        default=str
    )


@tool
def shipment_status_summary_tool() -> str:
    """Retrieve total shipments and shipment status distribution."""

    return json.dumps(

        get_shipment_status_summary(),

        default=str
    )

# COMMAND ----------

sql_tools = [

    shipment_details_tool,

    active_shipments_tool,

    shipment_tracking_tool,

    shipment_status_summary_tool
]

for agent_tool in sql_tools:

    print("Tool:", agent_tool.name)

    print("Description:", agent_tool.description)

    print("-" * 60)

print("Total SQL tools:", len(sql_tools))

# COMMAND ----------

import json
from pyspark.sql import functions as F

# Load Silver tables
SILVER = "logistics_catalog.silver"

shipments = spark.table(f"{SILVER}.shipments")
orders = spark.table(f"{SILVER}.orders")
suppliers = spark.table(f"{SILVER}.suppliers")
carriers = spark.table(f"{SILVER}.carriers")
vehicles = spark.table(f"{SILVER}.vehicles")
warehouses = spark.table(f"{SILVER}.warehouses")
vehicle_events = spark.table(f"{SILVER}.vehicle_events")

# Select available columns
def select_available(df, columns):
    return df.select(
        *[c for c in columns if c in df.columns]
    )

# Prepare consolidated shipment details
shipment_details_df = (
    shipments
    .join(
        select_available(orders, [
            "order_id", "order_date",
            "required_delivery_date",
            "order_priority", "total_order_value"
        ]),
        "order_id", "left"
    )
    .join(
        select_available(suppliers, [
            "supplier_id", "supplier_name",
            "supplier_type"
        ]),
        "supplier_id", "left"
    )
    .join(
        select_available(carriers, [
            "carrier_id", "carrier_name",
            "carrier_type"
        ]),
        "carrier_id", "left"
    )
    .join(
        select_available(vehicles, [
            "vehicle_id", "vehicle_type",
            "fuel_type", "capacity_kg"
        ]),
        "vehicle_id", "left"
    )
    .join(
        select_available(warehouses, [
            "warehouse_id", "warehouse_name"
        ]),
        "warehouse_id", "left"
    )
)

# Define shipment retrieval function
def get_shipment_details(shipment_id: str) -> dict:

    shipment_id = shipment_id.strip().upper()

    if not shipment_id:
        return {"status": "INVALID_INPUT"}

    records = shipment_details_df.filter(
        F.col("shipment_id") == shipment_id
    ).limit(2).collect()

    if not records:
        return {"status": "NOT_FOUND"}

    if len(records) > 1:
        return {"status": "DATA_QUALITY_ERROR"}

    return {
        "status": "SUCCESS",
        "shipment_id": shipment_id,
        "shipment_details": records[0].asDict(
            recursive=True
        )
    }

# Test the function
TEST_SHIPMENT_ID = "SHP01969"

result = get_shipment_details(TEST_SHIPMENT_ID)

print("Function available:", callable(get_shipment_details))

print(json.dumps(result, indent=4, default=str))

# COMMAND ----------

import json

print("Function available:", "get_shipment_details" in globals())

result = get_shipment_details("SHP01969")

print(json.dumps(result, indent=4, default=str))

# COMMAND ----------

tool_response = shipment_details_tool.invoke({

    "shipment_id": TEST_SHIPMENT_ID
})

display(

    json.loads(tool_response)
)

# COMMAND ----------

import json
from pyspark.sql import functions as F

shipments = spark.table(
    "logistics_catalog.silver.shipments"
)

def get_active_shipments(limit: int = 10) -> dict:

    limit = max(1, min(int(limit), 100))

    active_df = shipments.filter(
        F.col("shipment_status") == "In Transit"
    )

    records = active_df.select(
        "shipment_id",
        "shipment_status",
        "shipment_date",
        "expected_delivery_date",
        "carrier_id",
        "shipping_priority",
        "origin_region",
        "destination_region"
    ).orderBy(
        "expected_delivery_date",
        "shipment_id"
    ).limit(limit).collect()

    return {
        "status": "SUCCESS",
        "total_active_shipments": active_df.count(),
        "returned_shipments": len(records),
        "shipments": [
            row.asDict(recursive=True)
            for row in records
        ]
    }


def get_shipment_status_summary() -> dict:

    records = shipments.groupBy(
        "shipment_status"
    ).count().collect()

    return {
        "status": "SUCCESS",
        "total_shipments": sum(
            row["count"] for row in records
        ),
        "status_distribution": [
            row.asDict(recursive=True)
            for row in records
        ]
    }


# Test both functions

print("ACTIVE SHIPMENTS")
print(json.dumps(
    get_active_shipments(5),
    indent=4,
    default=str
))

print("\nSHIPMENT STATUS SUMMARY")
print(json.dumps(
    get_shipment_status_summary(),
    indent=4,
    default=str
))

# COMMAND ----------

import json
from pyspark.sql import functions as F

vehicle_events = spark.table(
    "logistics_catalog.silver.vehicle_events"
)

def get_shipment_tracking(
    shipment_id: str,
    limit: int = 10
) -> dict:

    shipment_id = shipment_id.strip().upper()
    limit = max(1, min(int(limit), 100))

    if "shipment_id" not in vehicle_events.columns:
        return {
            "status": "SCHEMA_REVIEW_REQUIRED",
            "message": "Shipment ID column unavailable"
        }

    timestamp_column = next(
        (
            column for column in [
                "event_timestamp",
                "event_time",
                "event_datetime"
            ]
            if column in vehicle_events.columns
        ),
        None
    )

    if timestamp_column is None:
        return {
            "status": "SCHEMA_REVIEW_REQUIRED",
            "available_columns": vehicle_events.columns
        }

    events = vehicle_events.filter(
        F.col("shipment_id") == shipment_id
    )

    records = events.orderBy(
        F.col(timestamp_column).desc_nulls_last()
    ).limit(limit).collect()

    return {
        "status": "SUCCESS" if records else "NO_EVENTS",
        "shipment_id": shipment_id,
        "total_tracking_events": events.count(),
        "tracking_events": [
            row.asDict(recursive=True)
            for row in records
        ]
    }


# Test tracking function

tracking_result = get_shipment_tracking(
    "SHP01969",
    limit=5
)

print(json.dumps(
    tracking_result,
    indent=4,
    default=str
))

# COMMAND ----------

import json
from langchain_core.tools import tool

required_functions = [
    "get_shipment_details",
    "get_active_shipments",
    "get_shipment_status_summary",
    "get_shipment_tracking"
]

missing_functions = [
    name for name in required_functions
    if not callable(globals().get(name))
]

assert not missing_functions, (
    f"Missing functions: {missing_functions}"
)


@tool
def shipment_details_tool(shipment_id: str) -> str:
    """Retrieve detailed information about a shipment."""

    return json.dumps(
        get_shipment_details(shipment_id),
        default=str
    )


@tool
def active_shipments_tool(limit: int = 10) -> str:
    """Retrieve active In Transit shipments."""

    return json.dumps(
        get_active_shipments(limit),
        default=str
    )


@tool
def shipment_tracking_tool(
    shipment_id: str,
    limit: int = 10
) -> str:
    """Retrieve recent recorded shipment tracking events."""

    return json.dumps(
        get_shipment_tracking(shipment_id, limit),
        default=str
    )


@tool
def shipment_status_summary_tool() -> str:
    """Retrieve overall shipment status distribution."""

    return json.dumps(
        get_shipment_status_summary(),
        default=str
    )


sql_tools = [
    shipment_details_tool,
    active_shipments_tool,
    shipment_tracking_tool,
    shipment_status_summary_tool
]

print("SQL tools created:", len(sql_tools))

for agent_tool in sql_tools:
    print(agent_tool.name)

# COMMAND ----------

import json
import pandas as pd

test_cases = [
    (
        "Shipment details",
        shipment_details_tool,
        {"shipment_id": "SHP01969"}
    ),
    (
        "Invalid shipment ID",
        shipment_details_tool,
        {"shipment_id": "INVALID_999"}
    ),
    (
        "Active shipments",
        active_shipments_tool,
        {"limit": 5}
    ),
    (
        "Shipment tracking",
        shipment_tracking_tool,
        {"shipment_id": "SHP01969", "limit": 5}
    ),
    (
        "Shipment status summary",
        shipment_status_summary_tool,
        {}
    )
]

test_results = []

for name, agent_tool, arguments in test_cases:

    try:
        response = json.loads(
            agent_tool.invoke(arguments)
        )

        expected_status = (
            "NOT_FOUND"
            if name == "Invalid shipment ID"
            else "SUCCESS"
        )

        test_results.append({
            "test_case": name,
            "response_status": response.get("status"),
            "validation": (
                "PASS"
                if response.get("status") == expected_status
                else "REVIEW"
            )
        })

    except Exception as error:

        test_results.append({
            "test_case": name,
            "response_status": str(error),
            "validation": "FAIL"
        })

display(pd.DataFrame(test_results))

print("Total tools:", len(sql_tools))

print(
    "Tests passed:",
    sum(r["validation"] == "PASS" for r in test_results),
    "/",
    len(test_results)
)