# Databricks notebook source
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json
import os
import sklearn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    brier_score_loss,
    log_loss
)

from sklearn.calibration import calibration_curve

CATALOG = "logistics_catalog"

MODEL_PATH = (
    "/Volumes/logistics_catalog/"
    "ml/model_artifacts/"
)

MODEL_NAME = "Gradient_Boosting_Weighted"

DECISION_THRESHOLD = 0.5

print("Libraries imported successfully")

# COMMAND ----------

with open(
    os.path.join(
        MODEL_PATH,
        "model_metadata.json"
    ),
    "r"
) as file:

    metadata = json.load(file)

assert metadata["sklearn_version"] == sklearn.__version__, (
    "Scikit-learn version mismatch"
)

final_model = joblib.load(
    os.path.join(
        MODEL_PATH,
        f"{MODEL_NAME}.joblib"
    )
)

numerical_features = metadata["numerical_features"]

categorical_features = metadata["categorical_features"]

feature_columns = metadata["feature_columns"]

target_column = metadata["target_column"]

print("Selected model:", MODEL_NAME)
print("Input features:", len(feature_columns))
print("Target variable:", target_column)
print("Decision threshold:", DECISION_THRESHOLD)

print("\nModel loaded successfully")

# COMMAND ----------

test_pd = spark.table(
    f"{CATALOG}.ml.shipment_test"
).orderBy("shipment_date", "shipment_id").toPandas()

print("Testing dataset shape:", test_pd.shape)

print("Earliest shipment:",
      test_pd["shipment_date"].min())

print("Latest shipment:",
      test_pd["shipment_date"].max())

display(
    test_pd[target_column]
    .value_counts()
    .sort_index()
    .reset_index()
)

# COMMAND ----------

X_test = test_pd[feature_columns].copy()

y_test = test_pd[target_column].astype(int)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

assert X_test.shape[1] == 30
assert set(y_test.unique()) == {0, 1}
assert test_pd["shipment_id"].is_unique

print("Testing dataset validation PASSED")

# COMMAND ----------

for column in numerical_features:

    X_test[column] = pd.to_numeric(
        X_test[column],
        errors="raise"
    ).astype(float)

for column in categorical_features:

    X_test[column] = X_test[column].map(
        lambda value: str(value)
        if pd.notna(value) else np.nan
    ).astype(object)

assert not np.isinf(
    X_test[numerical_features].to_numpy()
).any()

print("Feature data types validated")

missing_summary = pd.DataFrame({
    "feature": X_test.columns,
    "missing_count": X_test.isnull().sum().values
})

display(
    missing_summary.sort_values(
        "missing_count",
        ascending=False
    )
)

# COMMAND ----------

fitted_preprocessor = (
    final_model.named_steps["preprocessor"]
)

X_test_processed = (
    fitted_preprocessor.transform(X_test)
)

print("Original test shape:", X_test.shape)

print("Processed test shape:",
      X_test_processed.shape)

print("Missing values after preprocessing:",
      np.isnan(X_test_processed).sum())

assert np.isfinite(X_test_processed).all()

assert X_test_processed.shape[1] == 87

print("Test preprocessing validation PASSED")

# COMMAND ----------

delay_scores = (
    final_model.predict_proba(X_test)[:, 1]
)

y_pred = (
    delay_scores >= DECISION_THRESHOLD
).astype(int)

print("Total predictions:", len(y_pred))

print("Predicted on-time shipments:",
      (y_pred == 0).sum())

print("Predicted delayed shipments:",
      (y_pred == 1).sum())

print("Minimum delay score:",
      delay_scores.min())

print("Maximum delay score:",
      delay_scores.max())

print("Average delay score:",
      delay_scores.mean())

assert len(y_pred) == len(y_test)

assert np.all(
    (delay_scores >= 0) &
    (delay_scores <= 1)
)

print("Prediction generation successful")

# COMMAND ----------

prediction_df = pd.DataFrame({

    "shipment_id":
        test_pd["shipment_id"],

    "shipment_date":
        test_pd["shipment_date"],

    "actual_is_delayed":
        y_test.values,

    "predicted_is_delayed":
        y_pred,

    "delay_probability_score":
        delay_scores
})

prediction_df["actual_status"] = np.where(
    prediction_df["actual_is_delayed"] == 1,
    "Delayed",
    "On Time"
)

prediction_df["predicted_status"] = np.where(
    prediction_df["predicted_is_delayed"] == 1,
    "Delayed",
    "On Time"
)

prediction_df["prediction_correct"] = (
    prediction_df["actual_is_delayed"] ==
    prediction_df["predicted_is_delayed"]
)

display(prediction_df.head(20))

# COMMAND ----------

test_metrics = {

    "model_name": MODEL_NAME,

    "dataset": "Test",

    "total_records": len(y_test),

    "decision_threshold": DECISION_THRESHOLD,

    "accuracy": accuracy_score(
        y_test, y_pred
    ),

    "precision": precision_score(
        y_test, y_pred,
        zero_division=0
    ),

    "recall": recall_score(
        y_test, y_pred,
        zero_division=0
    ),

    "f1_score": f1_score(
        y_test, y_pred,
        zero_division=0
    ),

    "roc_auc": roc_auc_score(
        y_test, delay_scores
    ),

    "average_precision": average_precision_score(
        y_test, delay_scores
    ),

    "balanced_accuracy": balanced_accuracy_score(
        y_test, y_pred
    ),

    "brier_score": brier_score_loss(
        y_test, delay_scores
    ),

    "log_loss": log_loss(
        y_test, delay_scores,
        labels=[0, 1]
    )
}

test_metrics_df = pd.DataFrame(
    [test_metrics]
)

display(test_metrics_df.round(4))

# COMMAND ----------

report = classification_report(

    y_test,

    y_pred,

    labels=[0, 1],

    target_names=[
        "On Time",
        "Delayed"
    ],

    zero_division=0,

    output_dict=True
)

classification_report_df = (
    pd.DataFrame(report)
    .transpose()
    .reset_index()
    .rename(columns={
        "index": "class"
    })
)

display(
    classification_report_df.round(4)
)

# COMMAND ----------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

assert tn + fp == 376
assert fn + tp == 121

confusion_summary = pd.DataFrame({

    "prediction_type": [
        "True Negative",
        "False Positive",
        "False Negative",
        "True Positive"
    ],

    "count": [
        tn, fp, fn, tp
    ]
})

display(confusion_summary)

# COMMAND ----------

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=[
        "On Time",
        "Delayed"
    ]

).plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

plt.title(
    "Final Model - Test Confusion Matrix"
)

plt.tight_layout()
plt.show()

# COMMAND ----------

business_metrics = pd.DataFrame([{

    "total_shipments": len(y_test),

    "actual_delayed_shipments": int(tp + fn),

    "delay_alerts_generated": int(tp + fp),

    "delays_detected": int(tp),

    "delays_missed": int(fn),

    "unnecessary_alerts": int(fp),

    "delay_detection_rate_pct":
        round(tp / (tp + fn) * 100, 2),

    "missed_delay_rate_pct":
        round(fn / (tp + fn) * 100, 2),

    "alert_reliability_pct":
        round(
            tp / (tp + fp) * 100, 2
        ) if (tp + fp) > 0 else 0,

    "false_alert_percentage":
        round(
            fp / (tp + fp) * 100, 2
        ) if (tp + fp) > 0 else 0,

    "alert_volume_pct":
        round(
            (tp + fp) / len(y_test) * 100, 2
        )
}])

display(business_metrics)

# COMMAND ----------

fig, ax = plt.subplots(
    figsize=(8, 6)
)

RocCurveDisplay.from_predictions(

    y_test,

    delay_scores,

    name="Weighted Gradient Boosting",

    ax=ax
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Baseline"
)

ax.set_title(
    "Final Model - ROC Curve"
)

ax.legend(loc="lower right")

plt.tight_layout()
plt.show()

# COMMAND ----------

fig, ax = plt.subplots(
    figsize=(8, 6)
)

PrecisionRecallDisplay.from_predictions(

    y_test,

    delay_scores,

    name="Weighted Gradient Boosting",

    ax=ax
)

baseline_ap = y_test.mean()

ax.axhline(

    y=baseline_ap,

    linestyle="--",

    label=f"Prevalence Baseline: {baseline_ap:.4f}"
)

ax.set_title(
    "Final Model - Precision Recall Curve"
)

ax.legend()

plt.tight_layout()
plt.show()

# COMMAND ----------

training_results = spark.table(
    f"{CATALOG}.ml.model_training_results"
).toPandas()

validation_metrics = training_results.loc[
    training_results["model_name"] == MODEL_NAME
].iloc[0]

comparison_metrics = [

    "accuracy",

    "precision",

    "recall",

    "f1_score",

    "roc_auc",

    "average_precision",

    "balanced_accuracy"
]

generalization_df = pd.DataFrame({

    "metric": comparison_metrics,

    "validation_score": [
        validation_metrics[metric]
        for metric in comparison_metrics
    ],

    "test_score": [
        test_metrics[metric]
        for metric in comparison_metrics
    ]
})

generalization_df["test_minus_validation"] = (

    generalization_df["test_score"] -

    generalization_df["validation_score"]
)

display(
    generalization_df.round(4)
)

# COMMAND ----------

generalization_df.set_index(
    "metric"
)[
    [
        "validation_score",
        "test_score"
    ]
].plot(

    kind="bar",

    figsize=(12, 6),

    width=0.75
)

plt.title(
    "Validation vs Testing Performance"
)

plt.ylabel("Metric Score")
plt.xlabel("Evaluation Metric")
plt.ylim(0, 1)

plt.xticks(
    rotation=30,
    ha="right"
)

plt.legend()

plt.tight_layout()
plt.show()

# COMMAND ----------

dummy_model = joblib.load(

    os.path.join(
        MODEL_PATH,
        "Dummy_Baseline.joblib"
    )
)

dummy_predictions = (
    dummy_model.predict(X_test)
)

dummy_scores = (
    dummy_model.predict_proba(X_test)[:, 1]
)

dummy_metrics = {

    "accuracy": accuracy_score(
        y_test, dummy_predictions
    ),

    "precision": precision_score(
        y_test, dummy_predictions,
        zero_division=0
    ),

    "recall": recall_score(
        y_test, dummy_predictions,
        zero_division=0
    ),

    "f1_score": f1_score(
        y_test, dummy_predictions,
        zero_division=0
    ),

    "roc_auc": roc_auc_score(
        y_test, dummy_scores
    ),

    "average_precision": average_precision_score(
        y_test, dummy_scores
    ),

    "balanced_accuracy": balanced_accuracy_score(
        y_test, dummy_predictions
    )
}

baseline_comparison_df = pd.DataFrame({

    "metric": comparison_metrics,

    "dummy_baseline": [
        dummy_metrics[metric]
        for metric in comparison_metrics
    ],

    "final_model": [
        test_metrics[metric]
        for metric in comparison_metrics
    ]
})

baseline_comparison_df["improvement"] = (

    baseline_comparison_df["final_model"] -

    baseline_comparison_df["dummy_baseline"]
)

display(
    baseline_comparison_df.round(4)
)

# COMMAND ----------

fraction_positive, mean_predicted = (
    calibration_curve(

        y_test,

        delay_scores,

        n_bins=5,

        strategy="quantile"
    )
)

calibration_df = pd.DataFrame({

    "mean_predicted_probability":
        mean_predicted,

    "actual_delay_rate":
        fraction_positive
})

display(calibration_df.round(4))

plt.figure(figsize=(7, 6))

plt.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label="Weighted Gradient Boosting"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")

plt.ylabel("Actual Delay Rate")

plt.title("Probability Calibration Curve")

plt.xlim(0, 1)
plt.ylim(0, 1)

plt.legend()

plt.tight_layout()
plt.show()

# COMMAND ----------

train_distribution = spark.table(
    f"{CATALOG}.ml.shipment_train"
).selectExpr(
    "AVG(is_delayed) AS delay_rate"
).first()

historical_delay_rate = float(
    train_distribution["delay_rate"]
)

constant_probability = np.full(
    len(y_test),
    historical_delay_rate
)

probability_comparison_df = pd.DataFrame({

    "metric": [
        "Brier Score",
        "Log Loss"
    ],

    "historical_probability_baseline": [

        brier_score_loss(
            y_test,
            constant_probability
        ),

        log_loss(
            y_test,
            constant_probability,
            labels=[0, 1]
        )
    ],

    "final_model": [

        test_metrics["brier_score"],

        test_metrics["log_loss"]
    ]
})

print(
    "Historical training delay rate:",
    round(historical_delay_rate, 4)
)

display(
    probability_comparison_df.round(4)
)

# COMMAND ----------

conditions = [

    (y_test.values == 0) & (y_pred == 0),

    (y_test.values == 0) & (y_pred == 1),

    (y_test.values == 1) & (y_pred == 0),

    (y_test.values == 1) & (y_pred == 1)
]

outcome_labels = [

    "True Negative",

    "False Positive",

    "False Negative",

    "True Positive"
]

prediction_df["prediction_outcome"] = (

    np.select(

        conditions,

        outcome_labels,

        default="Unknown"
    )
)

display(

    prediction_df["prediction_outcome"]
    .value_counts()
    .reset_index()
)

# COMMAND ----------

error_analysis_df = prediction_df.merge(

    test_pd[

        [
            "shipment_id",
            "carrier_id",
            "distance_km",
            "origin_region",
            "destination_region",
            "shipping_priority",
            "delivery_type",
            "estimated_transit_hours",
            "order_processing_days"
        ]
    ],

    on="shipment_id",

    how="left",

    validate="one_to_one"
)

missed_delays = error_analysis_df.loc[

    error_analysis_df["prediction_outcome"]
    == "False Negative"
]

print(
    "Total missed delayed shipments:",
    len(missed_delays)
)

display(

    missed_delays.sort_values(
        "delay_probability_score",
        ascending=True
    ).head(20)
)

# COMMAND ----------

def evaluate_by_group(data, group_column):

    results = []

    for group, subset in data.groupby(
        group_column,
        dropna=False
    ):

        actual = subset["actual_is_delayed"]

        predicted = subset["predicted_is_delayed"]

        results.append({

            "group": str(group),

            "total_shipments": len(subset),

            "actual_delayed": int(actual.sum()),

            "predicted_delayed": int(predicted.sum()),

            "actual_delay_rate":
                actual.mean(),

            "accuracy": accuracy_score(
                actual,
                predicted
            ),

            "precision": precision_score(
                actual,
                predicted,
                zero_division=0
            ),

            "recall": recall_score(
                actual,
                predicted,
                zero_division=0
            ),

            "f1_score": f1_score(
                actual,
                predicted,
                zero_division=0
            ),

            "recall_defined":
                bool(actual.sum() > 0),

            "precision_defined":
                bool(predicted.sum() > 0)
        })

    return pd.DataFrame(results)

# COMMAND ----------

region_performance = evaluate_by_group(

    error_analysis_df,

    "origin_region"
)

priority_performance = evaluate_by_group(

    error_analysis_df,

    "shipping_priority"
)

carrier_performance = evaluate_by_group(

    error_analysis_df,

    "carrier_id"
)

print("Performance by Origin Region")

display(region_performance.round(4))

print("Performance by Shipping Priority")

display(priority_performance.round(4))

print("Performance by Carrier")

display(carrier_performance.round(4))

# COMMAND ----------

auc_improvement = (

    test_metrics["roc_auc"] -

    dummy_metrics["roc_auc"]
)

ap_improvement = (

    test_metrics["average_precision"] -

    dummy_metrics["average_precision"]
)

brier_baseline = (
    probability_comparison_df.loc[
        probability_comparison_df["metric"]
        == "Brier Score",
        "historical_probability_baseline"
    ].iloc[0]
)

assessment_df = pd.DataFrame([

    {
        "evaluation_check":
            "Model evaluated successfully",

        "status": "PASS"
    },

    {
        "evaluation_check":
            "ROC-AUC exceeds random baseline",

        "status":
            "PASS" if auc_improvement > 0
            else "REVIEW"
    },

    {
        "evaluation_check":
            "Average Precision exceeds baseline",

        "status":
            "PASS" if ap_improvement > 0
            else "REVIEW"
    },

    {
        "evaluation_check":
            "Model detects delayed shipments",

        "status":
            "PASS" if tp > 0
            else "REVIEW"
    },

    {
        "evaluation_check":
            "Probability error below historical baseline",

        "status":
            "PASS"
            if test_metrics["brier_score"] < brier_baseline
            else "REVIEW"
    },

    {
        "evaluation_check":
            "Production deployment approval",

        "status": "NOT APPROVED"
    }
])

display(assessment_df)

# COMMAND ----------

spark.createDataFrame(

    test_metrics_df

).write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(

        f"{CATALOG}.ml.final_model_evaluation"
    )

print("Final evaluation metrics saved")

# COMMAND ----------

prediction_df["model_name"] = MODEL_NAME

prediction_df["decision_threshold"] = (
    DECISION_THRESHOLD
)

prediction_df["dataset_type"] = (
    "Historical Test Evaluation"
)

spark.createDataFrame(

    prediction_df

).write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(

        f"{CATALOG}.ml.shipment_test_predictions"
    )

print("Test shipment predictions saved")

# COMMAND ----------

evaluation_tables = [

    (
        "model_generalization_results",
        generalization_df
    ),

    (
        "final_baseline_comparison",
        baseline_comparison_df
    ),

    (
        "model_business_evaluation",
        business_metrics
    ),

    (
        "model_probability_evaluation",
        probability_comparison_df
    ),

    (
        "model_readiness_assessment",
        assessment_df
    )
]

for table_name, dataframe in evaluation_tables:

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

final_model_config = {

    "selected_model": MODEL_NAME,

    "artifact_file":
        f"{MODEL_NAME}.joblib",

    "target_column": target_column,

    "feature_columns": feature_columns,

    "decision_threshold": DECISION_THRESHOLD,

    "selection_basis":
        "Module 6 validation performance",

    "training_records": 2262,

    "validation_records": 471,

    "testing_records": len(y_test),

    "class_weighting_applied": True,

    "probability_calibration_applied": False,

    "hyperparameter_optimization_applied": False,

    "deployment_status":
        "Demonstration candidate only",

    "test_metrics": test_metrics
}

with open(

    os.path.join(
        MODEL_PATH,
        "final_model_config.json"
    ),

    "w"

) as file:

    json.dump(

        final_model_config,

        file,

        indent=4
    )

print("Final model configuration saved")

# COMMAND ----------

print("=" * 60)

print("MODULE 7 - FINAL MODEL EVALUATION")

print("=" * 60)

print("Selected model:", MODEL_NAME)

print("Testing records:", len(y_test))

print("Input features:", len(feature_columns))

print("Decision threshold:", DECISION_THRESHOLD)

print("Accuracy:",
      round(test_metrics["accuracy"], 4))

print("Precision:",
      round(test_metrics["precision"], 4))

print("Recall:",
      round(test_metrics["recall"], 4))

print("F1-score:",
      round(test_metrics["f1_score"], 4))

print("ROC-AUC:",
      round(test_metrics["roc_auc"], 4))

print("Average Precision:",
      round(test_metrics["average_precision"], 4))

print("Delays detected:", tp)

print("Delays missed:", fn)

print("False alerts:", fp)

print("Model retrained: NO")

print("Test-based tuning performed: NO")

print("Probability calibration applied: NO")

print("Deployment status: Demonstration candidate")

print("=" * 60)

display(

    spark.sql(
        "SHOW TABLES IN logistics_catalog.ml"
    )
)

# COMMAND ----------

