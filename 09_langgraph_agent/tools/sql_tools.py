import json

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from langchain_core.tools import tool

SILVER = "logistics_catalog.silver"


# ============================================================
# 1. SPARK SESSION
# ============================================================

def get_spark():

    spark = SparkSession.getActiveSession()

    if spark is None:
        raise RuntimeError("No active Spark session available")

    return spark


# ============================================================
# 2. SHIPMENT DETAILS
# ============================================================

def get_shipment_details(shipment_id: str) -> dict:

    shipment_id = shipment_id.strip().upper()

    if not shipment_id:
        return {"status": "INVALID_INPUT"}

    spark = get_spark()

    shipments = spark.table(f"{SILVER}.shipments")

    orders = spark.table(f"{SILVER}.orders").select(
        "order_id",
        "order_date",
        "required_delivery_date",
        "order_priority",
        "total_order_value"
    )

    suppliers = spark.table(f"{SILVER}.suppliers").select(
        "supplier_id",
        "supplier_name",
        "supplier_type",
        F.col("region").alias("supplier_region")
    )

    carriers = spark.table(f"{SILVER}.carriers").select(
        "carrier_id",
        "carrier_name",
        "carrier_type",
        F.col("service_region").alias(
            "carrier_service_region"
        )
    )

    vehicles = spark.table(f"{SILVER}.vehicles").select(
        "vehicle_id",
        "vehicle_type",
        "fuel_type",
        "capacity_kg"
    )

    warehouses = spark.table(f"{SILVER}.warehouses").select(
        "warehouse_id",
        "warehouse_name",
        F.col("storage_capacity").alias(
            "warehouse_capacity"
        )
    )

    shipment_base = shipments.filter(
        F.col("shipment_id") == shipment_id
    ).select(
        "shipment_id",
        "order_id",
        "supplier_id",
        "warehouse_id",
        "carrier_id",
        "vehicle_id",
        "shipment_status",
        "delivery_status",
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
    )

    shipment_details = (
        shipment_base
        .join(orders, "order_id", "left")
        .join(suppliers, "supplier_id", "left")
        .join(carriers, "carrier_id", "left")
        .join(vehicles, "vehicle_id", "left")
        .join(warehouses, "warehouse_id", "left")
    )

    records = shipment_details.limit(2).collect()

    if not records:
        return {
            "status": "NOT_FOUND",
            "shipment_id": shipment_id
        }

    if len(records) > 1:
        return {
            "status": "DATA_QUALITY_ERROR",
            "shipment_id": shipment_id
        }

    return {
        "status": "SUCCESS",
        "shipment_id": shipment_id,
        "shipment_details": records[0].asDict(
            recursive=True
        )
    }


# ============================================================
# 3. ACTIVE SHIPMENTS
# ============================================================

def get_active_shipments(limit: int = 10) -> dict:

    spark = get_spark()

    limit = max(1, min(int(limit), 100))

    active_df = spark.table(
        f"{SILVER}.shipments"
    ).filter(
        F.col("shipment_status") == "In Transit"
    )

    records = (
        active_df.select(
            "shipment_id",
            "shipment_status",
            "shipment_date",
            "expected_delivery_date",
            "carrier_id",
            "shipping_priority",
            "origin_region",
            "destination_region"
        )
        .orderBy(
            F.col("expected_delivery_date").asc_nulls_last(),
            "shipment_id"
        )
        .limit(limit)
        .collect()
    )

    return {
        "status": "SUCCESS",
        "total_active_shipments": active_df.count(),
        "returned_shipments": len(records),
        "shipments": [
            row.asDict(recursive=True)
            for row in records
        ]
    }


# ============================================================
# 4. SHIPMENT TRACKING
# ============================================================

def get_shipment_tracking(
    shipment_id: str,
    limit: int = 10
) -> dict:

    spark = get_spark()

    shipment_id = shipment_id.strip().upper()

    limit = max(1, min(int(limit), 100))

    shipment = get_shipment_details(shipment_id)

    if shipment["status"] != "SUCCESS":
        return shipment

    vehicle_events = spark.table(
        f"{SILVER}.vehicle_events"
    )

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

    records = (
        events.orderBy(
            F.col(timestamp_column).desc_nulls_last()
        )
        .limit(limit)
        .collect()
    )

    return {
        "status": "SUCCESS" if records else "NO_EVENTS",
        "shipment_id": shipment_id,
        "total_tracking_events": events.count(),
        "returned_events": len(records),
        "tracking_events": [
            row.asDict(recursive=True)
            for row in records
        ]
    }


# ============================================================
# 5. SHIPMENT STATUS SUMMARY
# ============================================================

def get_shipment_status_summary() -> dict:

    spark = get_spark()

    records = (
        spark.table(f"{SILVER}.shipments")
        .groupBy("shipment_status")
        .count()
        .orderBy(F.desc("count"))
        .collect()
    )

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


# ============================================================
# 6. LANGGRAPH TOOL DEFINITIONS
# ============================================================

@tool
def shipment_details_tool(shipment_id: str) -> str:
    """Retrieve detailed shipment information using shipment ID."""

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
    """Retrieve recent recorded tracking events for a shipment."""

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


# ============================================================
# 7. EXPORT SQL TOOLS
# ============================================================

sql_tools = [
    shipment_details_tool,
    active_shipments_tool,
    shipment_tracking_tool,
    shipment_status_summary_tool
]