# Databricks notebook source
import pandas as pd
import numpy as np
import mlflow
import json
import os

from pyspark.sql import functions as F

CATALOG = "logistics_catalog"

MODEL_PATH = (
    "/Volumes/logistics_catalog/"
    "ml/model_artifacts/"
)

REGISTERED_MODEL_NAME = (
    "logistics_catalog.ml.shipment_delay_model"
)

LOW_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.60

print("Libraries imported successfully")

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")

MODEL_URI = (
    f"models:/{REGISTERED_MODEL_NAME}@Candidate"
)

risk_model = mlflow.pyfunc.load_model(
    MODEL_URI
)

print("Registered model loaded successfully")
print("Model URI:", MODEL_URI)

# COMMAND ----------

with open(
    os.path.join(
        MODEL_PATH,
        "model_metadata.json"
    ),
    "r"
) as file:

    metadata = json.load(file)

numerical_features = metadata[
    "numerical_features"
]

categorical_features = metadata[
    "categorical_features"
]

feature_columns = metadata[
    "feature_columns"
]

print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))
print("Total features:", len(feature_columns))

# COMMAND ----------

# MAGIC %md shippment risk loading the test data
# MAGIC

# COMMAND ----------

shipment_df = spark.table(
    f"{CATALOG}.ml.shipment_test"
)

shipment_pd = shipment_df.orderBy(
    "shipment_date",
    "shipment_id"
).toPandas()

print("Total shipments:", len(shipment_pd))

display(shipment_pd.head(5))

# COMMAND ----------

X_risk = shipment_pd[
    feature_columns
].copy()

for column in numerical_features:

    X_risk[column] = pd.to_numeric(
        X_risk[column],
        errors="raise"
    ).astype(float)

for column in categorical_features:

    X_risk[column] = X_risk[column].map(

        lambda value: str(value)
        if pd.notna(value) else np.nan

    ).astype(object)

assert X_risk.shape[1] == 30

print("Risk evaluation input shape:", X_risk.shape)

# COMMAND ----------

# MAGIC %md model prediction
# MAGIC

# COMMAND ----------

model_predictions = risk_model.predict(
    X_risk
)

assert len(model_predictions) == len(shipment_pd)

assert model_predictions[
    "delay_probability_score"
].between(0, 1).all()

display(model_predictions.head(10))

print("Total predictions:", len(model_predictions))

# COMMAND ----------

risk_df = pd.DataFrame({

    "shipment_id":
        shipment_pd["shipment_id"].values,

    "shipment_date":
        shipment_pd["shipment_date"].values,

    "carrier_id":
        shipment_pd["carrier_id"].values,

    "origin_region":
        shipment_pd["origin_region"].values,

    "destination_region":
        shipment_pd["destination_region"].values,

    "shipping_priority":
        shipment_pd["shipping_priority"].values,

    "distance_km":
        shipment_pd["distance_km"].values,

    "actual_is_delayed":
        shipment_pd["is_delayed"].values,

    "predicted_is_delayed":
        model_predictions[
            "predicted_is_delayed"
        ].values,

    "delay_probability_score":
        model_predictions[
            "delay_probability_score"
        ].values,

    "predicted_status":
        model_predictions[
            "predicted_status"
        ].values
})

display(risk_df.head(10))

# COMMAND ----------

# MAGIC %md assign the risks level

# COMMAND ----------

def classify_risk(score):

    if score < LOW_RISK_THRESHOLD:
        return "Low"

    elif score < HIGH_RISK_THRESHOLD:
        return "Medium"

    else:
        return "High"


risk_df["risk_level"] = risk_df[
    "delay_probability_score"
].apply(classify_risk)

display(
    risk_df[
        [
            "shipment_id",
            "delay_probability_score",
            "predicted_status",
            "risk_level"
        ]
    ].head(20)
)

# COMMAND ----------

risk_actions = {

    "Low":
        "Continue routine shipment monitoring",

    "Medium":
        "Monitor tracking updates and review ETA",

    "High":
        "Prioritize for manual review and assess "
        "possible escalation requirements"
}

risk_df["recommended_action"] = risk_df[
    "risk_level"
].map(risk_actions)

display(
    risk_df[
        [
            "shipment_id",
            "delay_probability_score",
            "risk_level",
            "recommended_action"
        ]
    ].head(20)
)

# COMMAND ----------

# MAGIC %md arranging priority

# COMMAND ----------

priority_mapping = {

    "High": 1,

    "Medium": 2,

    "Low": 3
}

risk_df["review_priority"] = risk_df[
    "risk_level"
].map(priority_mapping)

risk_df["manual_review_required"] = (

    risk_df["risk_level"] == "High"
)

display(

    risk_df.sort_values(

        by=[
            "review_priority",
            "delay_probability_score"
        ],

        ascending=[True, False]

    ).head(20)
)

# COMMAND ----------

# MAGIC %md shippement risk analytics
# MAGIC

# COMMAND ----------

risk_summary = (

    risk_df.groupby("risk_level")

    .agg(

        total_shipments=(
            "shipment_id", "count"
        ),

        average_delay_score=(
            "delay_probability_score", "mean"
        ),

        actual_delayed_shipments=(
            "actual_is_delayed", "sum"
        )
    )

    .reset_index()
)

risk_summary["percentage"] = (

    risk_summary["total_shipments"] /
    len(risk_df) * 100
)

risk_summary["actual_delay_rate_pct"] = (

    risk_summary["actual_delayed_shipments"] /
    risk_summary["total_shipments"] * 100
)

risk_summary = risk_summary.set_index(
    "risk_level"
).reindex(
    ["Low", "Medium", "High"]
).reset_index()

risk_summary[
    [
        "total_shipments",
        "actual_delayed_shipments",
        "percentage"
    ]
] = risk_summary[
    [
        "total_shipments",
        "actual_delayed_shipments",
        "percentage"
    ]
].fillna(0)

display(risk_summary.round(4))

# COMMAND ----------

# MAGIC %md Risk data quality checks

# COMMAND ----------

validation_results = {

    "total_records":
        len(risk_df),

    "unique_shipments":
        risk_df["shipment_id"].nunique(),

    "missing_risk_levels":
        risk_df["risk_level"].isnull().sum(),

    "missing_recommendations":
        risk_df["recommended_action"].isnull().sum(),

    "invalid_scores":
        (
            ~risk_df[
                "delay_probability_score"
            ].between(0, 1)
        ).sum(),

    "invalid_risk_levels":
        (
            ~risk_df["risk_level"].isin(
                ["Low", "Medium", "High"]
            )
        ).sum()
}

display(

    pd.DataFrame(
        [validation_results]
    )
)

assert validation_results[
    "total_records"
] == validation_results[
    "unique_shipments"
]

assert validation_results[
    "missing_risk_levels"
] == 0

assert validation_results[
    "missing_recommendations"
] == 0

assert validation_results[
    "invalid_scores"
] == 0

assert validation_results[
    "invalid_risk_levels"
] == 0

print("Risk data quality validation PASSED")

# COMMAND ----------

observed_rates = risk_summary[
    "actual_delay_rate_pct"
]

all_categories_present = (

    risk_summary["total_shipments"] > 0

).all()

if not all_categories_present:

    risk_validation_status = (
        "INSUFFICIENT CATEGORY COVERAGE"
    )

elif (

    observed_rates.iloc[0] <
    observed_rates.iloc[1] <
    observed_rates.iloc[2]
):

    risk_validation_status = (
        "EXPECTED RISK ORDERING OBSERVED"
    )

else:

    risk_validation_status = (
        "RISK DISCRIMINATION REVIEW REQUIRED"
    )

print(
    "Risk validation status:",
    risk_validation_status
)

display(

    risk_summary[

        [
            "risk_level",
            "total_shipments",
            "actual_delayed_shipments",
            "actual_delay_rate_pct"
        ]
    ]
)

# COMMAND ----------

region_risk_summary = (

    risk_df.groupby("origin_region")

    .agg(

        total_shipments=(
            "shipment_id", "count"
        ),

        average_delay_score=(
            "delay_probability_score", "mean"
        ),

        high_risk_shipments=(

            "risk_level",

            lambda x: (x == "High").sum()
        )
    )

    .reset_index()
)

region_risk_summary["high_risk_pct"] = (

    region_risk_summary["high_risk_shipments"] /

    region_risk_summary["total_shipments"]

    * 100
)

display(region_risk_summary.round(4))

# COMMAND ----------

priority_risk_summary = (

    risk_df.groupby("shipping_priority")

    .agg(

        total_shipments=(
            "shipment_id", "count"
        ),

        average_delay_score=(
            "delay_probability_score", "mean"
        ),

        high_risk_shipments=(

            "risk_level",

            lambda x: (x == "High").sum()
        )
    )

    .reset_index()
)

display(priority_risk_summary.round(4))

# COMMAND ----------

priority_risk_summary = (

    risk_df.groupby("shipping_priority")

    .agg(

        total_shipments=(
            "shipment_id", "count"
        ),

        average_delay_score=(
            "delay_probability_score", "mean"
        ),

        high_risk_shipments=(

            "risk_level",

            lambda x: (x == "High").sum()
        )
    )

    .reset_index()
)

display(priority_risk_summary.round(4))

# COMMAND ----------

carrier_risk_summary = (

    risk_df.groupby("carrier_id")

    .agg(

        total_shipments=(
            "shipment_id", "count"
        ),

        average_delay_score=(
            "delay_probability_score", "mean"
        ),

        high_risk_shipments=(

            "risk_level",

            lambda x: (x == "High").sum()
        )
    )

    .reset_index()
)

carrier_risk_summary["high_risk_pct"] = (

    carrier_risk_summary["high_risk_shipments"] /

    carrier_risk_summary["total_shipments"]

    * 100
)

display(

    carrier_risk_summary.sort_values(

        "high_risk_pct",

        ascending=False

    ).round(4)
)

# COMMAND ----------

from mlflow import MlflowClient

client = MlflowClient()

model_version = client.get_model_version_by_alias(

    REGISTERED_MODEL_NAME,

    "Candidate"
).version

risk_df["model_name"] = REGISTERED_MODEL_NAME

risk_df["model_version"] = str(model_version)

risk_df["model_alias"] = "Candidate"

risk_df["evaluation_timestamp"] = pd.Timestamp.now(
    tz="UTC"
).tz_localize(None)

risk_df["dataset_type"] = (
    "Historical Test Evaluation"
)

risk_df["probability_calibrated"] = False

risk_df["production_approved"] = False

risk_df["risk_validation_status"] = (
    risk_validation_status
)

display(risk_df.head(5))

# COMMAND ----------

spark.createDataFrame(

    risk_df

).write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(

        f"{CATALOG}.ml.shipment_risk_evaluation"
    )

print("Shipment risk evaluation table saved")

# COMMAND ----------

risk_tables = [

    (
        "shipment_risk_summary",
        risk_summary
    ),

    (
        "carrier_risk_summary",
        carrier_risk_summary
    ),

    (
        "region_risk_summary",
        region_risk_summary
    ),

    (
        "priority_risk_summary",
        priority_risk_summary
    )
]

for table_name, dataframe in risk_tables:

    spark.createDataFrame(

        dataframe

    ).write \
        .format("delta") \
        .mode("overwrite") \
        .option("overwriteSchema", "true") \
        .saveAsTable(

            f"{CATALOG}.ml.{table_name}"
        )

    print(f"Saved: {table_name}")

# COMMAND ----------

risk_configuration = {

    "low_risk_threshold": LOW_RISK_THRESHOLD,

    "high_risk_threshold": HIGH_RISK_THRESHOLD,

    "risk_categories": [
        "Low",
        "Medium",
        "High"
    ],

    "recommended_actions": risk_actions,

    "review_priority": priority_mapping,

    "registered_model": REGISTERED_MODEL_NAME,

    "model_version": str(model_version),

    "probability_calibrated": False,

    "thresholds_optimized": False,

    "production_approved": False,

    "purpose": "Capstone Demonstration"
}

with open(

    os.path.join(
        MODEL_PATH,
        "risk_configuration.json"
    ),

    "w"

) as file:

    json.dump(
        risk_configuration,
        file,
        indent=4
    )

print("Risk configuration saved successfully")

# COMMAND ----------

print("=" * 60)
print("MODULE 9 - SHIPMENT RISK EVALUATION")
print("=" * 60)

print("Registered model:", REGISTERED_MODEL_NAME)

print("Model version:", model_version)

print("Total shipments:", len(risk_df))

print(
    "Low-risk shipments:",
    (risk_df["risk_level"] == "Low").sum()
)

print(
    "Medium-risk shipments:",
    (risk_df["risk_level"] == "Medium").sum()
)

print(
    "High-risk shipments:",
    (risk_df["risk_level"] == "High").sum()
)

print(
    "Shipments flagged for manual review:",
    risk_df["manual_review_required"].sum()
)

print("Risk validation:", risk_validation_status)

print("Model retrained: NO")

print("Dataset: Historical Test Shipments")

print("Production approved: NO")

print("=" * 60)

display(

    spark.sql(
        "SHOW TABLES IN logistics_catalog.ml"
    )
)