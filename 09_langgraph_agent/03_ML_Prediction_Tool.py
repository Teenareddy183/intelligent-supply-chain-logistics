# Databricks notebook source
# MAGIC %pip install langgraph langchain-core langchain-openai databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import json
import pandas as pd
import numpy as np

from pyspark.sql import functions as F
from databricks.sdk import WorkspaceClient

CATALOG = "logistics_catalog"
SILVER = f"{CATALOG}.silver"

ML_ENDPOINT = "shipment-delay-endpoint"

MODEL_PATH = (
    "/Volumes/logistics_catalog/ml/model_artifacts/"
)

workspace = WorkspaceClient()

# Load model metadata
with open(
    os.path.join(MODEL_PATH, "model_metadata.json")
) as file:
    metadata = json.load(file)

# Load risk configuration
with open(
    os.path.join(MODEL_PATH, "risk_configuration.json")
) as file:
    risk_config = json.load(file)

feature_columns = metadata["feature_columns"]
numerical_features = metadata["numerical_features"]
categorical_features = metadata["categorical_features"]

LOW_RISK_THRESHOLD = risk_config["low_risk_threshold"]
HIGH_RISK_THRESHOLD = risk_config["high_risk_threshold"]

print("ML prediction environment initialized")
print("Total features:", len(feature_columns))
print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))
print("Low risk threshold:", LOW_RISK_THRESHOLD)
print("High risk threshold:", HIGH_RISK_THRESHOLD)

# COMMAND ----------

required_tables = [
    "shipments",
    "orders",
    "order_items",
    "suppliers",
    "carriers",
    "vehicles",
    "warehouses"
]

for table_name in required_tables:

    df = spark.table(
        f"logistics_catalog.silver.{table_name}"
    )

    print("=" * 60)
    print("TABLE:", table_name)
    print("COLUMNS:", df.columns)

print("=" * 60)

# COMMAND ----------

import json
import pandas as pd

from databricks.sdk import WorkspaceClient

workspace = WorkspaceClient()

MODEL_PATH = (
    "/Volumes/logistics_catalog/ml/model_artifacts/"
)

with open(
    MODEL_PATH + "model_metadata.json"
) as file:
    metadata = json.load(file)

feature_columns = metadata["feature_columns"]

sample_df = (
    spark.table(
        "logistics_catalog.ml.shipment_validation"
    )
    .select(*feature_columns)
    .dropna()
    .limit(1)
    .toPandas()
)

assert len(sample_df) == 1

for column in metadata["numerical_features"]:

    sample_df[column] = pd.to_numeric(
        sample_df[column]
    ).astype(float)

for column in metadata["categorical_features"]:

    sample_df[column] = sample_df[column].astype(str)

request_records = json.loads(
    sample_df.to_json(orient="records")
)

response = workspace.serving_endpoints.query(
    name="shipment-delay-endpoint",
    dataframe_records=request_records
)

print(
    json.dumps(
        response.as_dict(),
        indent=4,
        default=str
    )
)

# COMMAND ----------

import json
import pandas as pd
import numpy as np

from pyspark.sql import functions as F
from databricks.sdk import WorkspaceClient

SILVER = "logistics_catalog.silver"

MODEL_PATH = "/Volumes/logistics_catalog/ml/model_artifacts/"

with open(MODEL_PATH + "model_metadata.json") as file:
    metadata = json.load(file)

feature_columns = metadata["feature_columns"]
numerical_features = metadata["numerical_features"]
categorical_features = metadata["categorical_features"]


def prepare_shipment_features(shipment_id: str):

    shipment_id = shipment_id.strip().upper()

    # Retrieve requested shipment
    shipments = spark.table(f"{SILVER}.shipments").filter(
        F.col("shipment_id") == shipment_id
    )

    records = shipments.limit(2).collect()

    if not records:
        raise ValueError("Shipment not found")

    if len(records) > 1:
        raise ValueError("Duplicate shipment records found")

    if records[0]["shipment_status"] != "In Transit":
        raise ValueError(
            "Delay prediction is only available for In Transit shipments"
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

    # Order features
    orders = spark.table(f"{SILVER}.orders").select(
        "order_id",
        "order_date",
        "required_delivery_date",
        "order_priority",
        "total_order_value"
    )

    # Supplier features
    suppliers = spark.table(f"{SILVER}.suppliers").select(
        "supplier_id",
        "supplier_type",
        F.col("region").alias("supplier_region")
    )

    # Carrier features
    carriers = spark.table(f"{SILVER}.carriers").select(
        "carrier_id",
        "carrier_type"
    )

    # Vehicle features
    vehicles = spark.table(f"{SILVER}.vehicles").select(
        "vehicle_id",
        "vehicle_type",
        "fuel_type",
        "capacity_kg"
    )

    # Warehouse features
    warehouses = spark.table(f"{SILVER}.warehouses").select(
        "warehouse_id",
        F.col("storage_capacity").alias(
            "warehouse_capacity"
        )
    )

    # Aggregate order items
    order_items = spark.table(
        f"{SILVER}.order_items"
    ).filter(
        F.col("order_id") == records[0]["order_id"]
    )

    order_items_agg = order_items.groupBy("order_id").agg(
        F.sum("quantity").alias("total_order_quantity"),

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

    # Join datasets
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
    valid_condition = (
        F.col("shipment_date").isNotNull()
        & F.col("order_date").isNotNull()
        & F.col("expected_delivery_date").isNotNull()
        & F.col("required_delivery_date").isNotNull()
        & (F.col("order_date") <= F.col("shipment_date"))
        & (
            F.col("expected_delivery_date")
            >= F.col("shipment_date")
        )
        & (F.col("distance_km") > 0)
        & (F.col("estimated_transit_hours") > 0)
    )

    df = df.filter(valid_condition)

    if df.count() != 1:
        raise ValueError(
            "Shipment contains invalid or missing essential data"
        )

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

    # Time-based feature engineering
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
            F.datediff("shipment_date", "order_date")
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
    )

    # Transportation feature engineering
    df = (
        df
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

    # Validate feature availability
    missing_features = [
        column for column in feature_columns
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing ML features: {missing_features}"
        )

    # Convert into model input
    features = df.select(*feature_columns).toPandas()

    for column in numerical_features:
        features[column] = pd.to_numeric(
            features[column],
            errors="raise"
        ).astype(float)

    for column in categorical_features:
        features[column] = features[column].map(
            lambda value: str(value)
            if pd.notna(value) else np.nan
        ).astype(object)

    if np.isinf(
        features[numerical_features].to_numpy()
    ).any():
        raise ValueError("Invalid infinite feature values")

    assert features.shape == (1, 30)

    return features


print("Feature preparation function created successfully")

# COMMAND ----------

features = prepare_shipment_features("SHP01969")

print("Feature shape:", features.shape)

display(
    features.T.reset_index().rename(
        columns={
            "index": "feature_name",
            0: "feature_value"
        }
    )
)

# COMMAND ----------

import json
from databricks.sdk import WorkspaceClient

workspace = WorkspaceClient()

with open(
    "/Volumes/logistics_catalog/ml/model_artifacts/"
    "risk_configuration.json"
) as file:
    risk_config = json.load(file)


def predict_shipment_delay(shipment_id: str) -> dict:

    shipment_id = shipment_id.strip().upper()

    try:
        features = prepare_shipment_features(
            shipment_id
        )

        request_records = json.loads(
            features.to_json(orient="records")
        )

        # Invoke ML serving endpoint
        response = workspace.serving_endpoints.query(
            name="shipment-delay-endpoint",
            dataframe_records=request_records
        )

        response_data = response.as_dict()

        predictions = response_data.get(
            "predictions", []
        )

        if len(predictions) != 1:
            raise ValueError(
                "Unexpected endpoint response"
            )

        prediction = predictions[0]

        delay_score = float(
            prediction["delay_probability_score"]
        )

        if not 0 <= delay_score <= 1:
            raise ValueError("Invalid delay score")

        # Risk classification
        if delay_score < risk_config["low_risk_threshold"]:
            risk_level = "Low"

        elif delay_score < risk_config["high_risk_threshold"]:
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
                delay_score, 4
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

            "model_endpoint": "shipment-delay-endpoint",

            "probability_calibrated": False,

            "production_approved": False
        }

    except Exception as error:

        return {
            "status": "ERROR",
            "shipment_id": shipment_id,
            "message": str(error)
        }


print("ML prediction function created successfully")

# COMMAND ----------

prediction_result = predict_shipment_delay(
    "SHP01969"
)

print(
    json.dumps(
        prediction_result,
        indent=4,
        default=str
    )
)

# COMMAND ----------

import json
from langchain_core.tools import tool


@tool
def shipment_delay_tool(shipment_id: str) -> str:
    """
    Predict delivery delay risk for an In Transit shipment
    using its shipment ID.

    Returns the predicted delivery status, delay score,
    risk classification and recommended action.
    """

    result = predict_shipment_delay(shipment_id)

    return json.dumps(result, default=str)


print("ML agent tool created successfully")
print("Tool name:", shipment_delay_tool.name)

# COMMAND ----------

print(
    "Feature preparation:",
    callable(globals().get("prepare_shipment_features"))
)

print(
    "ML prediction:",
    callable(globals().get("predict_shipment_delay"))
)

print(
    "LangGraph ML tool:",
    "shipment_delay_tool" in globals()
)

# COMMAND ----------

tool_response = shipment_delay_tool.invoke({
    "shipment_id": "SHP01969"
})

print(
    json.dumps(
        json.loads(tool_response),
        indent=4
    )
)

# COMMAND ----------

import json
import pandas as pd
from langchain_core.tools import tool

@tool
def shipment_delay_tool(shipment_id: str) -> str:
    """Predict delivery delay risk for an active shipment."""

    return json.dumps(
        predict_shipment_delay(shipment_id),
        default=str
    )


test_cases = [
    ("Valid active shipment", "SHP01969", "SUCCESS"),
    ("Invalid shipment ID", "INVALID_999", "ERROR"),
    ("Empty shipment ID", "", "ERROR")
]

test_results = []

for name, shipment_id, expected in test_cases:

    response = json.loads(
        shipment_delay_tool.invoke({
            "shipment_id": shipment_id
        })
    )

    actual = response.get("status")

    test_results.append({
        "test_case": name,
        "expected_status": expected,
        "actual_status": actual,
        "validation": (
            "PASS" if actual == expected else "FAIL"
        )
    })

display(pd.DataFrame(test_results))

print(
    "Tests passed:",
    sum(r["validation"] == "PASS" for r in test_results),
    "/",
    len(test_results)
)