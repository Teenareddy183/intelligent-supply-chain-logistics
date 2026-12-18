import json
import pandas as pd
import numpy as np
from utils.spark_utils import get_spark

from pyspark.sql import functions as F
from databricks.sdk import WorkspaceClient
from langchain_core.tools import tool

#from tools.sql_tools import get_spark


SILVER = "logistics_catalog.silver"

ML_ENDPOINT = "shipment-delay-endpoint"

MODEL_PATH = "/Volumes/logistics_catalog/ml/model_artifacts/"


# ============================================================
# 1. LOAD MODEL CONFIGURATION
# ============================================================

def load_model_config():

    with open(
        MODEL_PATH + "model_metadata.json"
    ) as file:
        metadata = json.load(file)

    with open(
        MODEL_PATH + "risk_configuration.json"
    ) as file:
        risk_config = json.load(file)

    return metadata, risk_config


# ============================================================
# 2. AUTOMATIC FEATURE PREPARATION
# ============================================================

def prepare_shipment_features(shipment_id: str):

    spark = get_spark()

    metadata, _ = load_model_config()

    feature_columns = metadata["feature_columns"]
    numerical_features = metadata["numerical_features"]
    categorical_features = metadata["categorical_features"]

    shipment_id = shipment_id.strip().upper()

    if not shipment_id:
        raise ValueError("Shipment ID cannot be empty")

    shipments = spark.table(
        f"{SILVER}.shipments"
    ).filter(
        F.col("shipment_id") == shipment_id
    )

    records = shipments.limit(2).collect()

    if not records:
        raise ValueError("Shipment not found")

    if len(records) > 1:
        raise ValueError("Duplicate shipment records")

    if records[0]["shipment_status"] != "In Transit":
        raise ValueError(
            "Prediction is only available for In Transit shipments"
        )

    shipment_base = shipments.select(
        "shipment_id",
        "order_id",
        "supplier_id",
        "carrier_id",
        "vehicle_id",
        "warehouse_id",
        "shipment_date",
        "expected_delivery_date",
        "origin_city",
        "destination_city",
        "origin_region",
        "destination_region",
        "distance_km",
        "estimated_transit_hours",
        "delivery_type",
        "shipping_priority"
    )

    orders = spark.table(f"{SILVER}.orders").select(
        "order_id",
        "order_date",
        "required_delivery_date",
        "order_priority",
        "total_order_value"
    )

    suppliers = spark.table(f"{SILVER}.suppliers").select(
        "supplier_id",
        "supplier_type",
        F.col("region").alias("supplier_region")
    )

    carriers = spark.table(f"{SILVER}.carriers").select(
        "carrier_id",
        "carrier_type"
    )

    vehicles = spark.table(f"{SILVER}.vehicles").select(
        "vehicle_id",
        "vehicle_type",
        "fuel_type",
        "capacity_kg"
    )

    warehouses = spark.table(f"{SILVER}.warehouses").select(
        "warehouse_id",
        F.col("storage_capacity").alias(
            "warehouse_capacity"
        )
    )

    order_items = spark.table(
        f"{SILVER}.order_items"
    ).filter(
        F.col("order_id") == records[0]["order_id"]
    )

    order_items_agg = order_items.groupBy(
        "order_id"
    ).agg(

        F.sum("quantity").alias(
            "total_order_quantity"
        ),

        F.countDistinct("product_id").alias(
            "unique_products"
        ),

        F.count("order_item_id").alias(
            "total_order_items"
        ),

        F.countDistinct("supplier_id").alias(
            "order_supplier_count"
        )
    )

    # Join all source tables

    df = (
        shipment_base
        .join(orders, "order_id", "left")
        .join(suppliers, "supplier_id", "left")
        .join(carriers, "carrier_id", "left")
        .join(vehicles, "vehicle_id", "left")
        .join(warehouses, "warehouse_id", "left")
        .join(order_items_agg, "order_id", "left")
    )

    if df.count() != 1:
        raise ValueError("Shipment join validation failed")

    # Validate essential fields

    df = df.filter(
        F.col("shipment_date").isNotNull()
        & F.col("order_date").isNotNull()
        & F.col("required_delivery_date").isNotNull()
        & F.col("expected_delivery_date").isNotNull()
        & (
            F.col("order_date")
            <= F.col("shipment_date")
        )
        & (
            F.col("expected_delivery_date")
            >= F.col("shipment_date")
        )
        & (F.col("distance_km") > 0)
        & (F.col("estimated_transit_hours") > 0)
    )

    if df.count() != 1:
        raise ValueError("Invalid essential shipment data")

    # Missing order items indicator

    missing_condition = (
        F.col("total_order_quantity").isNull()
        | F.col("unique_products").isNull()
        | F.col("total_order_items").isNull()
        | F.col("order_supplier_count").isNull()
    )

    df = df.withColumn(
        "order_items_missing",
        F.when(missing_condition, 1).otherwise(0)
    )

    # Feature engineering

    df = (
        df

        .withColumn(
            "shipment_month",
            F.month("shipment_date")
        )

        .withColumn(
            "shipment_day_of_week",
            F.dayofweek("shipment_date")
        )

        .withColumn(
            "is_weekend",
            F.when(
                F.col("shipment_day_of_week").isin(1, 7),
                1
            ).otherwise(0)
        )

        .withColumn(
            "order_processing_days",
            F.datediff(
                "shipment_date",
                "order_date"
            )
        )

        .withColumn(
            "required_delivery_days",
            F.datediff(
                "required_delivery_date",
                "shipment_date"
            )
        )

        .withColumn(
            "delivery_schedule_slack",
            F.datediff(
                "required_delivery_date",
                "expected_delivery_date"
            )
        )

        .withColumn(
            "required_avg_speed_kmph",
            F.col("distance_km")
            / F.col("estimated_transit_hours")
        )

        .withColumn(
            "same_city_delivery",
            F.when(
                F.col("origin_city")
                == F.col("destination_city"),
                1
            ).otherwise(0)
        )

        .withColumn(
            "same_region_delivery",
            F.when(
                F.col("origin_region")
                == F.col("destination_region"),
                1
            ).otherwise(0)
        )
    )

    # Validate feature contract

    missing_features = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    features = df.select(
        *feature_columns
    ).toPandas()

    # Numerical feature conversion

    for col in numerical_features:

        features[col] = pd.to_numeric(
            features[col],
            errors="raise"
        ).astype(float)

    # Categorical feature conversion

    for col in categorical_features:

        features[col] = features[col].map(
            lambda value: str(value)
            if pd.notna(value) else np.nan
        ).astype(object)

    if np.isinf(
        features[numerical_features].to_numpy()
    ).any():
        raise ValueError("Infinite feature values found")

    if features.shape != (1, 30):
        raise ValueError(
            f"Unexpected feature shape: {features.shape}"
        )

    return features


# ============================================================
# 3. ML ENDPOINT INVOCATION
# ============================================================

def predict_shipment_delay(shipment_id: str) -> dict:

    shipment_id = shipment_id.strip().upper()

    try:

        _, risk_config = load_model_config()

        features = prepare_shipment_features(
            shipment_id
        )

        workspace = WorkspaceClient()

        response = workspace.serving_endpoints.query(
            name=ML_ENDPOINT,
            dataframe_records=json.loads(
                features.to_json(orient="records")
            )
        )

        predictions = response.as_dict().get(
            "predictions", []
        )

        if len(predictions) != 1:
            raise ValueError("Invalid endpoint response")

        prediction = predictions[0]

        score = float(
            prediction["delay_probability_score"]
        )

        if not 0 <= score <= 1:
            raise ValueError("Invalid delay score")

        # Risk classification

        if score < risk_config["low_risk_threshold"]:

            risk_level = "Low"

        elif score < risk_config["high_risk_threshold"]:

            risk_level = "Medium"

        else:

            risk_level = "High"

        return {
            "status": "SUCCESS",

            "shipment_id": shipment_id,

            "predicted_is_delayed": int(
                prediction["predicted_is_delayed"]
            ),

            "predicted_status": prediction[
                "predicted_status"
            ],

            "delay_probability_score": round(
                score, 4
            ),

            "risk_level": risk_level,

            "recommended_action": risk_config[
                "recommended_actions"
            ][risk_level],

            "review_priority": risk_config[
                "review_priority"
            ][risk_level],

            "manual_review_required": (
                risk_level == "High"
            ),

            "model_endpoint": ML_ENDPOINT,

            "probability_calibrated": False,

            "production_approved": False
        }

    except Exception as error:

        return {
            "status": "ERROR",
            "shipment_id": shipment_id,
            "message": str(error)
        }


# ============================================================
# 4. LANGGRAPH ML TOOL
# ============================================================

@tool
def shipment_delay_tool(shipment_id: str) -> str:
    """
    Predict delivery delay risk for an In Transit shipment
    using its shipment ID.

    Returns predicted delivery status, delay score,
    risk classification and recommended action.
    """

    return json.dumps(
        predict_shipment_delay(shipment_id),
        default=str
    )