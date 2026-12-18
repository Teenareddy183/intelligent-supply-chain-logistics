# Databricks notebook source
import mlflow
import mlflow.sklearn
import mlflow.pyfunc

import pandas as pd
import numpy as np
import joblib
import json
import os
import sklearn

from mlflow import MlflowClient
from mlflow.models import infer_signature

CATALOG = "logistics_catalog"

MODEL_PATH = (
    "/Volumes/logistics_catalog/"
    "ml/model_artifacts/"
)

MODEL_NAME = "Gradient_Boosting_Weighted"

REGISTERED_MODEL_NAME = (
    "logistics_catalog.ml.shipment_delay_model"
)

ENDPOINT_NAME = "shipment-delay-endpoint"

print("MLflow version:", mlflow.__version__)
print("Scikit-learn version:", sklearn.__version__)
print("Libraries imported successfully")

# COMMAND ----------

mlflow.set_tracking_uri("databricks")

mlflow.set_registry_uri("databricks-uc")

current_user = spark.sql(
    "SELECT current_user()"
).first()[0]

EXPERIMENT_NAME = (
    f"/Users/{current_user}/"
    "Logistics_Shipment_Delay_Prediction"
)

experiment = mlflow.set_experiment(
    EXPERIMENT_NAME
)

print("Experiment name:", EXPERIMENT_NAME)
print("Experiment ID:", experiment.experiment_id)

print("Tracking URI:", mlflow.get_tracking_uri())
print("Registry URI:", mlflow.get_registry_uri())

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

target_column = metadata[
    "target_column"
]

trained_model_names = metadata[
    "trained_models"
]

class_weights = metadata[
    "class_weights"
]

assert metadata["sklearn_version"] == sklearn.__version__, (
    "Scikit-learn version mismatch"
)

print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))
print("Total input features:", len(feature_columns))
print("Target:", target_column)
print("Available models:", len(trained_model_names))

for name in trained_model_names:
    print(name)

# COMMAND ----------

loaded_models = {}

for model_name in trained_model_names:

    model_file = os.path.join(
        MODEL_PATH,
        f"{model_name}.joblib"
    )

    loaded_models[model_name] = joblib.load(
        model_file
    )

    print(f"Loaded: {model_name}")

print("\nTotal models loaded:", len(loaded_models))

# COMMAND ----------

training_results = spark.table(
    f"{CATALOG}.ml.model_training_results"
).toPandas()

overfitting_results = spark.table(
    f"{CATALOG}.ml.model_overfitting_analysis"
).toPandas()

display(training_results.round(4))

display(overfitting_results.round(4))

# COMMAND ----------

evaluation_table = (
    f"{CATALOG}.ml.final_model_evaluation"
)

if spark.catalog.tableExists(evaluation_table):

    final_evaluation = spark.table(
        evaluation_table
    ).toPandas()

    print("Final test evaluation available")

    display(final_evaluation.round(4))

else:

    final_evaluation = None

    print(
        "Module 7 test evaluation results "
        "are not available yet"
    )

# COMMAND ----------

validation_pd = spark.table(
    f"{CATALOG}.ml.shipment_validation"
).toPandas()

X_val = validation_pd[
    feature_columns
].copy()

for column in numerical_features:

    X_val[column] = pd.to_numeric(
        X_val[column],
        errors="raise"
    ).astype(float)

for column in categorical_features:

    X_val[column] = X_val[column].map(
        lambda value: str(value)
        if pd.notna(value) else np.nan
    ).astype(object)

input_example = X_val.dropna().head(5).copy()

assert len(input_example) == 5

print("Input example shape:", input_example.shape)

display(input_example)

# COMMAND ----------

metrics_to_log = [

    "accuracy",

    "precision",

    "recall",

    "f1_score",

    "roc_auc",

    "average_precision",

    "balanced_accuracy",

    "true_negative",

    "false_positive",

    "false_negative",

    "true_positive",

    "training_time_seconds"
]

print("Metrics configured:", len(metrics_to_log))

# COMMAND ----------

mlflow_run_details = []

for model_name, pipeline in loaded_models.items():

    result = training_results.loc[
        training_results["model_name"] == model_name
    ].iloc[0]

    overfit_result = overfitting_results.loc[
        overfitting_results["model_name"] == model_name
    ].iloc[0]

    estimator = pipeline.named_steps["model"]

    with mlflow.start_run(
        run_name=model_name
    ) as run:

        mlflow.set_tags({

            "project":
                "Intelligent Supply Chain and Logistics",

            "task":
                "Shipment Delay Prediction",

            "model_name":
                model_name,

            "model_stage":
                "Historical Training Experiment",

            "training_strategy":
                "Chronological Split",

            "selected_candidate":
                str(model_name == MODEL_NAME),

            "retrained":
                "False"
        })

        mlflow.log_params({

            "training_records": 2262,

            "validation_records": 471,

            "input_features": 30,

            "encoded_features": 87,

            "numerical_features": 17,

            "categorical_features": 13,

            "decision_threshold": 0.5,

            "class_weighting_applied":
                model_name.endswith("_Weighted")
        })

        estimator_params = {

            f"model_{key}": str(value)

            for key, value in
            estimator.get_params().items()
        }

        mlflow.log_params(estimator_params)

        if model_name.endswith("_Weighted"):

            mlflow.log_params({

                "on_time_class_weight":
                    class_weights["0"],

                "delayed_class_weight":
                    class_weights["1"]
            })

        for metric in metrics_to_log:

            mlflow.log_metric(

                f"validation_{metric}",

                float(result[metric])
            )

        mlflow.log_metrics({

            "training_roc_auc":
                float(
                    overfit_result["training_roc_auc"]
                ),

            "training_average_precision":
                float(
                    overfit_result[
                        "training_average_precision"
                    ]
                ),

            "roc_auc_gap":
                float(
                    overfit_result["roc_auc_gap"]
                ),

            "average_precision_gap":
                float(
                    overfit_result[
                        "average_precision_gap"
                    ]
                )
        })

        mlflow.log_artifact(

            os.path.join(
                MODEL_PATH,
                f"{model_name}.joblib"
            ),

            artifact_path="trained_pipeline"
        )

        mlflow_run_details.append({

            "model_name": model_name,

            "run_id": run.info.run_id,

            "experiment_id":
                run.info.experiment_id,

            "validation_roc_auc":
                float(result["roc_auc"]),

            "validation_f1_score":
                float(result["f1_score"]),

            "validation_average_precision":
                float(result["average_precision"])
        })

        print(f"Logged: {model_name}")
        print(f"Run ID: {run.info.run_id}")
        print("-" * 50)

print("\nAll seven model experiments logged")

# COMMAND ----------

runs_df = pd.DataFrame(
    mlflow_run_details
)

display(
    runs_df.sort_values(
        "validation_average_precision",
        ascending=False
    )
)

assert len(runs_df) == 7

assert runs_df["run_id"].nunique() == 7

print("Experiment tracking validation PASSED")

# COMMAND ----------

spark.createDataFrame(

    runs_df

).write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(

        f"{CATALOG}.ml.mlflow_experiment_runs"
    )

print("MLflow experiment references saved")

# COMMAND ----------

final_config_path = os.path.join(
    MODEL_PATH,
    "final_model_config.json"
)

if os.path.exists(final_config_path):

    with open(
        final_config_path,
        "r"
    ) as file:

        final_config = json.load(file)

    MODEL_NAME = final_config[
        "selected_model"
    ]

    DECISION_THRESHOLD = final_config[
        "decision_threshold"
    ]

else:

    MODEL_NAME = "Gradient_Boosting_Weighted"

    DECISION_THRESHOLD = 0.5

selected_model = loaded_models[
    MODEL_NAME
]

print("Selected model:", MODEL_NAME)
print("Decision threshold:", DECISION_THRESHOLD)

# COMMAND ----------

class ShipmentDelayModel(
    mlflow.pyfunc.PythonModel
):

    def __init__(
        self,
        numerical_features,
        categorical_features,
        feature_columns,
        decision_threshold=0.5
    ):

        self.numerical_features = numerical_features

        self.categorical_features = categorical_features

        self.feature_columns = feature_columns

        self.decision_threshold = decision_threshold

    def load_context(self, context):

        import joblib

        self.pipeline = joblib.load(

            context.artifacts["trained_pipeline"]
        )

    def predict(
        self,
        context,
        model_input,
        params=None
    ):

        import pandas as pd
        import numpy as np

        missing_columns = [

            column

            for column in self.feature_columns

            if column not in model_input.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing features: {missing_columns}"
            )

        X = model_input[
            self.feature_columns
        ].copy()

        for column in self.numerical_features:

            X[column] = pd.to_numeric(
                X[column],
                errors="raise"
            ).astype(float)

        for column in self.categorical_features:

            X[column] = X[column].map(

                lambda value: str(value)

                if pd.notna(value)

                else np.nan

            ).astype(object)

        if np.isinf(
            X[self.numerical_features].to_numpy()
        ).any():

            raise ValueError(
                "Infinite numerical input detected"
            )

        probabilities = (
            self.pipeline.predict_proba(X)[:, 1]
        )

        predictions = (

            probabilities >=
            self.decision_threshold

        ).astype(int)

        return pd.DataFrame({

            "predicted_is_delayed":
                predictions,

            "delay_probability_score":
                probabilities,

            "predicted_status":

                np.where(

                    predictions == 1,

                    "Delayed",

                    "On Time"
                )
        })

# COMMAND ----------

shipment_model = ShipmentDelayModel(

    numerical_features=numerical_features,

    categorical_features=categorical_features,

    feature_columns=feature_columns,

    decision_threshold=DECISION_THRESHOLD
)

shipment_model.pipeline = selected_model

sample_predictions = shipment_model.predict(

    context=None,

    model_input=input_example
)

display(sample_predictions)

assert len(sample_predictions) == len(input_example)

assert sample_predictions[
    "delay_probability_score"
].between(0, 1).all()

print("Prediction wrapper validation PASSED")

# COMMAND ----------

from mlflow.types import (
    Schema,
    ColSpec
)

from mlflow.models import ModelSignature

input_schema = Schema(

    [

        ColSpec(
            "double",
            column,
            required=True
        )

        for column in numerical_features
    ]

    +

    [

        ColSpec(
            "string",
            column,
            required=True
        )

        for column in categorical_features
    ]
)

output_schema = infer_signature(
    input_example,
    sample_predictions
).outputs

signature = ModelSignature(

    inputs=input_schema,

    outputs=output_schema
)

print(signature)

# COMMAND ----------

import cloudpickle

selected_result = training_results.loc[

    training_results["model_name"] == MODEL_NAME

].iloc[0]

with mlflow.start_run(

    run_name="Final_Shipment_Delay_Model"

) as final_run:

    mlflow.set_tags({

        "project":
            "Intelligent Supply Chain and Logistics",

        "model_name":
            MODEL_NAME,

        "model_purpose":
            "Shipment Delay Prediction",

        "deployment_status":
            "Demonstration Only",

        "probability_calibrated":
            "False",

        "production_approved":
            "False"
    })

    mlflow.log_params({

        "selected_model": MODEL_NAME,

        "input_features": 30,

        "decision_threshold":
            DECISION_THRESHOLD,

        "training_records": 2262,

        "validation_records": 471
    })

    for metric in metrics_to_log:

        mlflow.log_metric(

            f"validation_{metric}",

            float(selected_result[metric])
        )

    if final_evaluation is not None:

        test_rows = final_evaluation.loc[
            final_evaluation["model_name"]
            == MODEL_NAME
        ]

        if not test_rows.empty:

            test_result = test_rows.iloc[0]

            for metric in [

                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "average_precision",
                "balanced_accuracy",
                "brier_score",
                "log_loss"
            ]:

                if metric in test_result.index:

                    mlflow.log_metric(

                        f"test_{metric}",

                        float(test_result[metric])
                    )

    mlflow.log_artifact(

        os.path.join(
            MODEL_PATH,
            "model_metadata.json"
        )
    )

    model_info = mlflow.pyfunc.log_model(

        artifact_path="shipment_delay_model",

        python_model=ShipmentDelayModel(

            numerical_features=numerical_features,

            categorical_features=categorical_features,

            feature_columns=feature_columns,

            decision_threshold=DECISION_THRESHOLD
        ),

        artifacts={

            "trained_pipeline":

                os.path.join(

                    MODEL_PATH,

                    f"{MODEL_NAME}.joblib"
                )
        },

        signature=signature,

        input_example=input_example,

        pip_requirements=[

            f"mlflow=={mlflow.__version__}",

            f"scikit-learn=={sklearn.__version__}",

            f"pandas=={pd.__version__}",

            f"numpy=={np.__version__}",

            f"joblib=={joblib.__version__}",

            f"cloudpickle=={cloudpickle.__version__}"
        ]
    )

    FINAL_RUN_ID = final_run.info.run_id

    FINAL_MODEL_URI = model_info.model_uri

print("Final model logged successfully")

print("Run ID:", FINAL_RUN_ID)

print("Model URI:", FINAL_MODEL_URI)

# COMMAND ----------

registered_model = mlflow.register_model(

    model_uri=FINAL_MODEL_URI,

    name=REGISTERED_MODEL_NAME,

    await_registration_for=300
)

MODEL_VERSION = str(
    registered_model.version
)

print("Model registered successfully")

print("Registered model:",
      REGISTERED_MODEL_NAME)

print("Model version:",
      MODEL_VERSION)

print("Registration status:",
      registered_model.status)

# COMMAND ----------

client = MlflowClient()

client.update_registered_model(

    name=REGISTERED_MODEL_NAME,

    description=(
        "Shipment delay prediction model for the "
        "Intelligent Supply Chain and Logistics "
        "Management capstone. Uses Weighted Gradient "
        "Boosting with 30 dispatch-time candidate "
        "features. Demonstration only; predictive "
        "performance and probability reliability "
        "require improvement."
    )
)

client.update_model_version(

    name=REGISTERED_MODEL_NAME,

    version=MODEL_VERSION,

    description=(
        "Selected using chronological validation. "
        "Includes preprocessing, binary prediction "
        "and uncalibrated delay probability scores."
    )
)

client.set_registered_model_alias(

    name=REGISTERED_MODEL_NAME,

    alias="Candidate",

    version=MODEL_VERSION
)

print("Model description updated")

print("Alias assigned: Candidate")

# COMMAND ----------

registered_model_uri = (

    f"models:/{REGISTERED_MODEL_NAME}@Candidate"
)

registered_pipeline = mlflow.pyfunc.load_model(

    registered_model_uri
)

registered_predictions = (
    registered_pipeline.predict(
        input_example
    )
)

display(registered_predictions)

assert np.allclose(

    sample_predictions[
        "delay_probability_score"
    ],

    registered_predictions[
        "delay_probability_score"
    ]
)

assert np.array_equal(

    sample_predictions[
        "predicted_is_delayed"
    ],

    registered_predictions[
        "predicted_is_delayed"
    ]
)

print("Registered model validation PASSED")

# COMMAND ----------

from databricks.sdk import WorkspaceClient

from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    ServedEntityInput
)

from databricks.sdk.errors import NotFound

import time

workspace = WorkspaceClient()

print("Databricks SDK initialized")

# COMMAND ----------

try:

    existing_endpoint = (
        workspace.serving_endpoints.get(
            name=ENDPOINT_NAME
        )
    )

    print("Endpoint already exists")
    print(existing_endpoint)

except NotFound:

    endpoint_config = EndpointCoreConfigInput(

        name=ENDPOINT_NAME,

        served_entities=[

            ServedEntityInput(

                name="shipment-delay-model",

                entity_name=REGISTERED_MODEL_NAME,

                entity_version=MODEL_VERSION,

                workload_size="Small",

                scale_to_zero_enabled=True
            )
        ]
    )

    endpoint = workspace.serving_endpoints.create(

        name=ENDPOINT_NAME,

        config=endpoint_config
    )

    print("=" * 60)
    print("ENDPOINT CREATION REQUEST SUCCESSFUL")
    print("=" * 60)

    print("Endpoint:", ENDPOINT_NAME)
    print("Registered model:", REGISTERED_MODEL_NAME)
    print("Model version:", MODEL_VERSION)
    print("Deployment initiated")

# COMMAND ----------

endpoint_ready = False

for attempt in range(40):

    endpoint = workspace.serving_endpoints.get(

        name=ENDPOINT_NAME
    )

    ready = getattr(
        endpoint.state.ready,
        "value",
        str(endpoint.state.ready)
    )

    config_update = getattr(
        endpoint.state.config_update,
        "value",
        str(endpoint.state.config_update)
    )

    print(

        f"Check {attempt + 1} | "

        f"Ready: {ready} | "

        f"Config: {config_update}"
    )

    if (

        ready == "READY"

        and

        config_update == "NOT_UPDATING"
    ):

        endpoint_ready = True

        print("\nENDPOINT DEPLOYED SUCCESSFULLY")

        break

    if config_update == "UPDATE_FAILED":

        raise RuntimeError(
            "Endpoint deployment failed. "
            "Inspect serving endpoint build logs."
        )

    time.sleep(30)

if not endpoint_ready:

    print(
        "Endpoint is not ready yet. "
        "Check its status in the Serving UI."
    )

# COMMAND ----------

endpoint = workspace.serving_endpoints.get(

    name=ENDPOINT_NAME
)

served_entities = endpoint.config.served_entities

for entity in served_entities:

    print("Entity name:", entity.entity_name)

    print("Entity version:", entity.entity_version)

assert any(

    entity.entity_name == REGISTERED_MODEL_NAME

    and

    str(entity.entity_version) == MODEL_VERSION

    for entity in served_entities
)

print("Endpoint model version validation PASSED")

# COMMAND ----------

sample_request = input_example.head(3).copy()

request_records = json.loads(

    sample_request.to_json(
        orient="records"
    )
)

payload = {

    "dataframe_records": request_records
}

print(
    json.dumps(
        payload,
        indent=4
    )
)

# COMMAND ----------

response = workspace.serving_endpoints.query(

    name=ENDPOINT_NAME,

    dataframe_records=request_records
)

response_data = response.as_dict()

print(
    json.dumps(

        response_data,

        indent=4,

        default=str
    )
)

# COMMAND ----------

endpoint_predictions = pd.DataFrame(

    response_data["predictions"]
)

local_predictions = registered_pipeline.predict(

    sample_request
)

assert np.allclose(

    endpoint_predictions[
        "delay_probability_score"
    ],

    local_predictions[
        "delay_probability_score"
    ]
)

assert np.array_equal(

    endpoint_predictions[
        "predicted_is_delayed"
    ],

    local_predictions[
        "predicted_is_delayed"
    ]
)

display(endpoint_predictions)

print("Endpoint prediction validation PASSED")

# COMMAND ----------

deployment_config = {

    "model_name": MODEL_NAME,

    "registered_model_name":
        REGISTERED_MODEL_NAME,

    "model_version":
        MODEL_VERSION,

    "model_alias":
        "Candidate",

    "mlflow_run_id":
        FINAL_RUN_ID,

    "experiment_id":
        experiment.experiment_id,

    "endpoint_name":
        ENDPOINT_NAME,

    "endpoint_url":

        workspace.config.host.rstrip("/")

        + f"/serving-endpoints/{ENDPOINT_NAME}/invocations",

    "decision_threshold":
        DECISION_THRESHOLD,

    "input_features":
        feature_columns,

    "output_columns": [

        "predicted_is_delayed",

        "delay_probability_score",

        "predicted_status"
    ],

    "probability_calibrated": False,

    "production_approved": False,

    "deployment_purpose":
        "Capstone Demonstration"
}

with open(

    os.path.join(

        MODEL_PATH,

        "deployment_config.json"
    ),

    "w"

) as file:

    json.dump(

        deployment_config,

        file,

        indent=4
    )

print("Deployment configuration saved")

# COMMAND ----------

deployment_summary = pd.DataFrame([{

    "model_name": MODEL_NAME,

    "registered_model_name":
        REGISTERED_MODEL_NAME,

    "model_version":
        MODEL_VERSION,

    "model_alias":
        "Candidate",

    "endpoint_name":
        ENDPOINT_NAME,

    "mlflow_run_id":
        FINAL_RUN_ID,

    "decision_threshold":
        DECISION_THRESHOLD,

    "deployment_status":
        "READY",

    "production_approved":
        False
}])

spark.createDataFrame(

    deployment_summary

).write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(

        f"{CATALOG}.ml.model_deployment_metadata"
    )

display(deployment_summary)

# COMMAND ----------

print("=" * 60)

print("MODULE 8 - MLFLOW AND MODEL DEPLOYMENT")

print("=" * 60)

print("Experiments logged:", len(runs_df))

print("Experiment ID:",
      experiment.experiment_id)

print("Selected model:",
      MODEL_NAME)

print("Registered model:",
      REGISTERED_MODEL_NAME)

print("Model version:",
      MODEL_VERSION)

print("Model alias: Candidate")

print("Serving endpoint:",
      ENDPOINT_NAME)

print("Model retrained: NO")

print("Probability calibration applied: NO")

print("Feature importance performed: NO")

print("SHAP explainability performed: NO")

print("Deployment purpose: Capstone Demonstration")

print("=" * 60)

display(

    spark.sql(
        "SHOW TABLES IN logistics_catalog.ml"
    )
)

# COMMAND ----------

from databricks.sdk import WorkspaceClient

workspace = WorkspaceClient()

ML_ENDPOINT_URL = (
    workspace.config.host.rstrip("/")
    + "/serving-endpoints/shipment-delay-endpoint/invocations"
)

print("ML Endpoint URL:", ML_ENDPOINT_URL)