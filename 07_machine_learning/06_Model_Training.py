# Databricks notebook source
import pandas as pd
import numpy as np
import time
import sklearn

from sklearn.base import clone

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyClassifier

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix
)

RANDOM_STATE = 42
CATALOG = "logistics_catalog"

print("Libraries imported successfully")
print("Scikit-learn version:", sklearn.__version__)

# COMMAND ----------

train_pd = spark.table(
    f"{CATALOG}.ml.shipment_train"
).toPandas()

validation_pd = spark.table(
    f"{CATALOG}.ml.shipment_validation"
).toPandas()

print("Training dataset:", train_pd.shape)
print("Validation dataset:", validation_pd.shape)

# COMMAND ----------

feature_config = spark.table(
    f"{CATALOG}.ml.feature_configuration"
).orderBy("feature_order").toPandas()

numerical_features = feature_config.loc[
    feature_config["feature_type"] == "numerical",
    "feature_name"
].tolist()

categorical_features = feature_config.loc[
    feature_config["feature_type"] == "categorical",
    "feature_name"
].tolist()

target_column = feature_config.loc[
    feature_config["feature_role"] == "target",
    "feature_name"
].iloc[0]

feature_columns = (
    numerical_features + categorical_features
)

print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))
print("Total input features:", len(feature_columns))
print("Target column:", target_column)

# COMMAND ----------

X_train = train_pd[feature_columns].copy()

y_train = train_pd[target_column].astype(int)

X_val = validation_pd[feature_columns].copy()

y_val = validation_pd[target_column].astype(int)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

# COMMAND ----------

for dataset in [X_train, X_val]:

    for column in numerical_features:

        dataset[column] = pd.to_numeric(
            dataset[column],
            errors="raise"
        ).astype(float)

    for column in categorical_features:

        dataset[column] = dataset[column].map(
            lambda value: str(value)
            if pd.notna(value) else np.nan
        ).astype(object)

assert not np.isinf(
    X_train[numerical_features].to_numpy()
).any()

assert not np.isinf(
    X_val[numerical_features].to_numpy()
).any()

assert set(y_train.unique()) == {0, 1}
assert set(y_val.unique()) == {0, 1}

print("Feature data types validated successfully")

# COMMAND ----------

numerical_pipeline_linear = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)

numerical_pipeline_tree = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

print("Numerical pipelines created")

# COMMAND ----------

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

print("Categorical pipeline created")

# COMMAND ----------

linear_preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numerical_pipeline_linear,
            numerical_features
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features
        )
    ],
    remainder="drop"
)

tree_preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numerical_pipeline_tree,
            numerical_features
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features
        )
    ],
    remainder="drop"
)

print("Preprocessors created successfully")

# COMMAND ----------

preprocessing_check = clone(
    linear_preprocessor
)

X_train_processed = (
    preprocessing_check.fit_transform(X_train)
)

X_val_processed = (
    preprocessing_check.transform(X_val)
)

print("Original training shape:",
      X_train.shape)

print("Processed training shape:",
      X_train_processed.shape)

print("Processed validation shape:",
      X_val_processed.shape)

print("Missing training values:",
      np.isnan(X_train_processed).sum())

print("Missing validation values:",
      np.isnan(X_val_processed).sum())

assert np.isfinite(X_train_processed).all()
assert np.isfinite(X_val_processed).all()

print("Preprocessing validation PASSED")

# COMMAND ----------

imputer = (
    preprocessing_check
    .named_transformers_["num"]
    .named_steps["imputer"]
)

imputation_summary = pd.DataFrame({
    "feature": numerical_features,
    "training_median": imputer.statistics_,
    "missing_before": (
        X_train[numerical_features]
        .isnull()
        .sum()
        .values
    )
})

display(
    imputation_summary[
        imputation_summary["missing_before"] > 0
    ]
)

# COMMAND ----------

weights_pd = spark.table(
    f"{CATALOG}.ml.class_weights"
).toPandas()

class_weights = {
    int(row["class_label"]):
    float(row["class_weight"])
    for _, row in weights_pd.iterrows()
}

sample_weights = y_train.map(
    class_weights
).to_numpy(dtype=float)

print("Class weights:", class_weights)

print("Total sample weights:",
      len(sample_weights))

print("Minimum weight:",
      sample_weights.min())

print("Maximum weight:",
      sample_weights.max())

print("Total effective weight:",
      sample_weights.sum())

# COMMAND ----------

model_results = []
trained_models = {}

def evaluate_model(
    model_name,
    model,
    X,
    y,
    training_time
):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    results = {
        "model_name": model_name,

        "accuracy": accuracy_score(
            y, predictions
        ),

        "precision": precision_score(
            y, predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y, predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y, predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y, probabilities
        ),

        "average_precision": average_precision_score(
            y, probabilities
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
        ),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),

        "training_time_seconds": training_time
    }

    model_results.append(results)

    print(f"\nModel: {model_name}")

    for metric, value in results.items():

        if metric != "model_name":

            if isinstance(value, (float, np.floating)):
                print(f"{metric}: {value:.4f}")
            else:
                print(f"{metric}: {value}")

    return results

# COMMAND ----------

def train_and_evaluate(
    model_name,
    estimator,
    preprocessor,
    use_sample_weights=False
):

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                clone(preprocessor)
            ),
            (
                "model",
                clone(estimator)
            )
        ]
    )

    start_time = time.perf_counter()

    if use_sample_weights:

        pipeline.fit(
            X_train,
            y_train,
            model__sample_weight=sample_weights
        )

    else:

        pipeline.fit(
            X_train,
            y_train
        )

    training_time = (
        time.perf_counter() - start_time
    )

    trained_models[model_name] = pipeline

    evaluate_model(
        model_name,
        pipeline,
        X_val,
        y_val,
        training_time
    )

    return pipeline

# COMMAND ----------

dummy_model = train_and_evaluate(

    model_name="Dummy_Baseline",

    estimator=DummyClassifier(
        strategy="most_frequent"
    ),

    preprocessor=tree_preprocessor
)

# COMMAND ----------

lr_unweighted = train_and_evaluate(

    model_name="Logistic_Regression_Unweighted",

    estimator=LogisticRegression(
        max_iter=2000,
        C=1.0,
        solver="lbfgs",
        random_state=RANDOM_STATE
    ),

    preprocessor=linear_preprocessor
)

# COMMAND ----------

lr_weighted = train_and_evaluate(

    model_name="Logistic_Regression_Weighted",

    estimator=LogisticRegression(
        max_iter=2000,
        C=1.0,
        solver="lbfgs",
        class_weight=class_weights,
        random_state=RANDOM_STATE
    ),

    preprocessor=linear_preprocessor
)

# COMMAND ----------

rf_unweighted = train_and_evaluate(

    model_name="Random_Forest_Unweighted",

    estimator=RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=2
    ),

    preprocessor=tree_preprocessor
)

# COMMAND ----------

rf_weighted = train_and_evaluate(

    model_name="Random_Forest_Weighted",

    estimator=RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight=class_weights,
        random_state=RANDOM_STATE,
        n_jobs=2
    ),

    preprocessor=tree_preprocessor
)

# COMMAND ----------

gb_unweighted = train_and_evaluate(

    model_name="Gradient_Boosting_Unweighted",

    estimator=GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_split=10,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=RANDOM_STATE
    ),

    preprocessor=tree_preprocessor
)

# COMMAND ----------

gb_weighted = train_and_evaluate(

    model_name="Gradient_Boosting_Weighted",

    estimator=GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_split=10,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=RANDOM_STATE
    ),

    preprocessor=tree_preprocessor,

    use_sample_weights=True
)

# COMMAND ----------

results_df = pd.DataFrame(model_results)

results_df = results_df.drop_duplicates(
    subset=["model_name"],
    keep="last"
)

results_df = results_df.sort_values(
    by=[
        "average_precision",
        "roc_auc",
        "f1_score"
    ],
    ascending=False
).reset_index(drop=True)

comparison_columns = [
    "model_name",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "average_precision",
    "balanced_accuracy",
    "training_time_seconds"
]

display(
    results_df[comparison_columns].round(4)
)

print("Total models trained:", len(results_df))

# COMMAND ----------

import matplotlib.pyplot as plt

plot_df = results_df.set_index("model_name")

metrics_to_plot = [
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "average_precision"
]

plot_df[metrics_to_plot].plot(
    kind="barh",
    figsize=(13, 8),
    width=0.8
)

plt.title(
    "Shipment Delay Prediction - Model Comparison"
)

plt.xlabel("Validation Score")
plt.ylabel("Model")
plt.xlim(0, 1.05)

plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.08),
    ncol=3
)

plt.tight_layout()
plt.show()

# COMMAND ----------

weight_comparison = []

model_pairs = [
    (
        "Logistic Regression",
        "Logistic_Regression_Unweighted",
        "Logistic_Regression_Weighted"
    ),
    (
        "Random Forest",
        "Random_Forest_Unweighted",
        "Random_Forest_Weighted"
    ),
    (
        "Gradient Boosting",
        "Gradient_Boosting_Unweighted",
        "Gradient_Boosting_Weighted"
    )
]

for name, unweighted, weighted in model_pairs:

    u = results_df.loc[
        results_df["model_name"] == unweighted
    ].iloc[0]

    w = results_df.loc[
        results_df["model_name"] == weighted
    ].iloc[0]

    weight_comparison.append({

        "model": name,

        "unweighted_recall": u["recall"],

        "weighted_recall": w["recall"],

        "recall_change": (
            w["recall"] - u["recall"]
        ),

        "unweighted_f1": u["f1_score"],

        "weighted_f1": w["f1_score"],

        "f1_change": (
            w["f1_score"] - u["f1_score"]
        ),

        "average_precision_change": (
            w["average_precision"] -
            u["average_precision"]
        )
    })

weight_comparison_df = pd.DataFrame(
    weight_comparison
)

display(weight_comparison_df.round(4))

# COMMAND ----------

confusion_columns = [
    "model_name",
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive"
]

display(
    results_df[confusion_columns]
)

# COMMAND ----------

baseline = results_df.loc[
    results_df["model_name"] == "Dummy_Baseline"
].iloc[0]

baseline_comparison = results_df.copy()

baseline_comparison["roc_auc_improvement"] = (
    baseline_comparison["roc_auc"] -
    baseline["roc_auc"]
)

baseline_comparison["ap_improvement"] = (
    baseline_comparison["average_precision"] -
    baseline["average_precision"]
)

baseline_comparison["f1_improvement"] = (
    baseline_comparison["f1_score"] -
    baseline["f1_score"]
)

display(
    baseline_comparison[
        [
            "model_name",
            "roc_auc",
            "roc_auc_improvement",
            "average_precision",
            "ap_improvement",
            "f1_score",
            "f1_improvement"
        ]
    ].round(4)
)

# COMMAND ----------

overfitting_results = []

for model_name, pipeline in trained_models.items():

    train_probabilities = (
        pipeline.predict_proba(X_train)[:, 1]
    )

    val_probabilities = (
        pipeline.predict_proba(X_val)[:, 1]
    )

    train_auc = roc_auc_score(
        y_train,
        train_probabilities
    )

    val_auc = roc_auc_score(
        y_val,
        val_probabilities
    )

    train_ap = average_precision_score(
        y_train,
        train_probabilities
    )

    val_ap = average_precision_score(
        y_val,
        val_probabilities
    )

    overfitting_results.append({

        "model_name": model_name,

        "training_roc_auc": train_auc,

        "validation_roc_auc": val_auc,

        "roc_auc_gap": train_auc - val_auc,

        "training_average_precision": train_ap,

        "validation_average_precision": val_ap,

        "average_precision_gap": train_ap - val_ap
    })

overfitting_df = pd.DataFrame(
    overfitting_results
)

display(
    overfitting_df.sort_values(
        "validation_roc_auc",
        ascending=False
    ).round(4)
)

# COMMAND ----------

results_spark_df = spark.createDataFrame(
    results_df
)

results_spark_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(
        f"{CATALOG}.ml.model_training_results"
    )

print("Model training results saved")

# COMMAND ----------

spark.createDataFrame(
    overfitting_df
).write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(
        f"{CATALOG}.ml.model_overfitting_analysis"
    )

print("Overfitting analysis saved")

# COMMAND ----------

spark.sql("""
CREATE VOLUME IF NOT EXISTS
logistics_catalog.ml.model_artifacts
""")

display(
    spark.sql(
        "SHOW VOLUMES IN logistics_catalog.ml"
    )
)

# COMMAND ----------

import joblib
import os

MODEL_PATH = (
    "/Volumes/logistics_catalog/"
    "ml/model_artifacts/"
)

os.makedirs(
    MODEL_PATH,
    exist_ok=True
)

for model_name, pipeline in trained_models.items():

    file_path = os.path.join(
        MODEL_PATH,
        f"{model_name}.joblib"
    )

    joblib.dump(
        pipeline,
        file_path
    )

    print(
        f"Saved: {model_name}.joblib"
    )

print("\nAll model pipelines saved successfully")

# COMMAND ----------

import json

model_metadata = {

    "target_column": target_column,

    "numerical_features": numerical_features,

    "categorical_features": categorical_features,

    "feature_columns": feature_columns,

    "class_weights": class_weights,

    "training_records": len(X_train),

    "validation_records": len(X_val),

    "random_state": RANDOM_STATE,

    "sklearn_version": sklearn.__version__,

    "trained_models": list(
        trained_models.keys()
    )
}

metadata_path = os.path.join(
    MODEL_PATH,
    "model_metadata.json"
)

with open(metadata_path, "w") as file:

    json.dump(
        model_metadata,
        file,
        indent=4
    )

print("Model metadata saved successfully")

# COMMAND ----------

display(
    dbutils.fs.ls(MODEL_PATH)
)

# COMMAND ----------

reloaded_model = joblib.load(

    os.path.join(
        MODEL_PATH,
        "Logistic_Regression_Weighted.joblib"
    )
)

sample_input = X_val.head(5)

original_probabilities = (
    trained_models[
        "Logistic_Regression_Weighted"
    ].predict_proba(sample_input)[:, 1]
)

reloaded_probabilities = (
    reloaded_model.predict_proba(
        sample_input
    )[:, 1]
)

assert np.allclose(
    original_probabilities,
    reloaded_probabilities
)

display(
    pd.DataFrame({
        "shipment_id": (
            validation_pd["shipment_id"]
            .head(5)
            .values
        ),

        "actual_is_delayed": (
            y_val.head(5).values
        ),

        "predicted_is_delayed": (
            reloaded_model.predict(
                sample_input
            )
        ),

        "delay_probability_score": (
            reloaded_probabilities
        )
    })
)

print("Model reload validation PASSED")

# COMMAND ----------

print("=" * 60)
print("MODULE 6 - MODEL TRAINING SUMMARY")
print("=" * 60)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Input features:", len(feature_columns))

print("Numerical features:",
      len(numerical_features))

print("Categorical features:",
      len(categorical_features))

print("Models trained:",
      len(trained_models))

print("Class weights applied:",
      class_weights)

print("Testing dataset used: NO")

print("Model artifact path:",
      MODEL_PATH)

display(
    spark.sql(
        "SHOW TABLES IN logistics_catalog.ml"
    )
)

# COMMAND ----------

