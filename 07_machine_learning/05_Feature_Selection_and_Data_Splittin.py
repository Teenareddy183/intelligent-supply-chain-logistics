# Databricks notebook source
from pyspark.sql import functions as F
import pandas as pd
import numpy as np

CATALOG = "logistics_catalog"

df = spark.table(
    f"{CATALOG}.ml.shipment_engineered_features"
)

print("Total records:", df.count())
print("Total columns:", len(df.columns))

# COMMAND ----------

numerical_features = [
    "distance_km",
    "estimated_transit_hours",
    "capacity_kg",
    "warehouse_capacity",
    "total_order_value",
    "total_order_quantity",
    "unique_products",
    "total_order_items",
    "order_supplier_count",
    "order_items_missing",
    "order_processing_days",
    "required_delivery_days",
    "delivery_schedule_slack",
    "required_avg_speed_kmph",
    "same_city_delivery",
    "same_region_delivery",
    "is_weekend"
]

print("Numerical features:", len(numerical_features))

# COMMAND ----------

categorical_features = [
    "carrier_id",
    "carrier_type",
    "origin_region",
    "destination_region",
    "delivery_type",
    "shipping_priority",
    "supplier_type",
    "supplier_region",
    "vehicle_type",
    "fuel_type",
    "order_priority",
    "shipment_month",
    "shipment_day_of_week"
]

print("Categorical features:", len(categorical_features))

# COMMAND ----------

feature_columns = (
    numerical_features + categorical_features
)

target_column = "is_delayed"

reference_columns = [
    "shipment_id",
    "shipment_date",
    "actual_delivery_date"
]

print("Total input features:", len(feature_columns))
print("Target variable:", target_column)

excluded_columns = [
    c for c in df.columns
    if c not in feature_columns
    and c != target_column
]

print("\nExcluded from model inputs:")

for column in excluded_columns:
    print(column)

# COMMAND ----------

missing_columns = [
    c for c in feature_columns
    if c not in df.columns
]

leakage_columns = [
    "actual_delivery_date",
    "actual_transit_hours",
    "delay_hours",
    "delivery_status",
    "shipment_status",
    "is_delayed"
]

leakage_detected = [
    c for c in feature_columns
    if c in leakage_columns
]

print("Missing feature columns:", missing_columns)
print("Data leakage columns:", leakage_detected)

assert len(missing_columns) == 0
assert len(leakage_detected) == 0
assert len(feature_columns) == len(set(feature_columns))

print("Feature selection validation PASSED")

# COMMAND ----------

selected_df = df.select(
    *reference_columns,
    *feature_columns,
    target_column
)

print("Total records:", selected_df.count())
print("Total columns:", len(selected_df.columns))

display(selected_df.limit(5))

# COMMAND ----------

date_distribution = (
    selected_df.groupBy("shipment_date")
    .count()
    .orderBy("shipment_date")
    .toPandas()
)

date_distribution["cumulative_count"] = (
    date_distribution["count"].cumsum()
)

total_records = selected_df.count()

train_cutoff = date_distribution.loc[
    date_distribution["cumulative_count"]
    >= total_records * 0.70,
    "shipment_date"
].iloc[0]

validation_cutoff = date_distribution.loc[
    date_distribution["cumulative_count"]
    >= total_records * 0.85,
    "shipment_date"
].iloc[0]

print("Training cutoff:", train_cutoff)
print("Validation cutoff:", validation_cutoff)

print("Earliest shipment:",
      date_distribution["shipment_date"].min())

print("Latest shipment:",
      date_distribution["shipment_date"].max())

# COMMAND ----------

train_df = selected_df.filter(
    (F.col("shipment_date") < F.lit(train_cutoff)) &
    (F.col("actual_delivery_date") < F.lit(train_cutoff))
)

validation_df = selected_df.filter(
    (F.col("shipment_date") >= F.lit(train_cutoff)) &
    (F.col("shipment_date") < F.lit(validation_cutoff)) &
    (F.col("actual_delivery_date") < F.lit(validation_cutoff))
)

test_df = selected_df.filter(
    F.col("shipment_date") >= F.lit(validation_cutoff)
)

train_count = train_df.count()
validation_count = validation_df.count()
test_count = test_df.count()

print("Training records:", train_count)
print("Validation records:", validation_count)
print("Testing records:", test_count)

print(
    "Total retained records:",
    train_count + validation_count + test_count
)

print(
    "Excluded boundary records:",
    total_records -
    (train_count + validation_count + test_count)
)

# COMMAND ----------

datasets = [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]

for name, dataset in datasets:

    print("\n", name)

    display(
        dataset.agg(
            F.count("*").alias("records"),

            F.min("shipment_date")
            .alias("earliest_shipment"),

            F.max("shipment_date")
            .alias("latest_shipment"),

            F.max("actual_delivery_date")
            .alias("latest_actual_delivery")
        )
    )

# COMMAND ----------

train_ids = train_df.select("shipment_id")
validation_ids = validation_df.select("shipment_id")
test_ids = test_df.select("shipment_id")

train_validation_overlap = (
    train_ids.intersect(validation_ids).count()
)

train_test_overlap = (
    train_ids.intersect(test_ids).count()
)

validation_test_overlap = (
    validation_ids.intersect(test_ids).count()
)

print("Train-Validation overlap:",
      train_validation_overlap)

print("Train-Test overlap:",
      train_test_overlap)

print("Validation-Test overlap:",
      validation_test_overlap)

assert train_validation_overlap == 0
assert train_test_overlap == 0
assert validation_test_overlap == 0

print("Dataset overlap validation PASSED")

# COMMAND ----------

for name, dataset in datasets:

    print("\n", name, "class distribution")

    count = dataset.count()

    display(
        dataset.groupBy("is_delayed")
        .count()
        .withColumn(
            "percentage",
            F.round(
                F.col("count") / count * 100,
                2
            )
        )
        .orderBy("is_delayed")
    )

    assert dataset.select("is_delayed").distinct().count() == 2

# COMMAND ----------

from sklearn.utils.class_weight import compute_class_weight

y_train_weights = (
    train_df.select("is_delayed")
    .toPandas()["is_delayed"]
    .astype(int)
)

classes = np.array([0, 1])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train_weights
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

print("Class weights:", class_weights)

print("On-time weight:", class_weights[0])
print("Delayed weight:", class_weights[1])

print(
    "Minority-to-majority weight ratio:",
    round(class_weights[1] / class_weights[0], 2)
)

# COMMAND ----------

train_pd = train_df.toPandas()

validation_pd = validation_df.toPandas()

test_pd = test_df.toPandas()

print("Training shape:", train_pd.shape)
print("Validation shape:", validation_pd.shape)
print("Testing shape:", test_pd.shape)

# COMMAND ----------

X_train = train_pd[feature_columns].copy()
y_train = train_pd[target_column].astype(int)

X_val = validation_pd[feature_columns].copy()
y_val = validation_pd[target_column].astype(int)

X_test = test_pd[feature_columns].copy()
y_test = test_pd[target_column].astype(int)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nX_val:", X_val.shape)
print("y_val:", y_val.shape)

print("\nX_test:", X_test.shape)
print("y_test:", y_test.shape)

# COMMAND ----------

for dataset in [X_train, X_val, X_test]:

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

print("Numerical features:",
      len(numerical_features))

print("Categorical features:",
      len(categorical_features))

display(
    X_train.dtypes.astype(str)
    .reset_index()
    .rename(columns={
        "index": "feature",
        0: "data_type"
    })
)

# COMMAND ----------

missing_summary = pd.DataFrame({
    "feature": X_train.columns,
    "missing_count": X_train.isnull().sum().values
})

display(
    missing_summary.sort_values(
        "missing_count",
        ascending=False
    )
)

# COMMAND ----------

split_tables = [
    ("shipment_train", train_df),
    ("shipment_validation", validation_df),
    ("shipment_test", test_df)
]

for table_name, dataset in split_tables:

    full_table_name = (
        f"{CATALOG}.ml.{table_name}"
    )

    dataset.write \
        .format("delta") \
        .mode("overwrite") \
        .option("overwriteSchema", "true") \
        .saveAsTable(full_table_name)

    print(
        f"Saved {full_table_name} | "
        f"Records: {dataset.count()}"
    )

# COMMAND ----------

feature_config = [
    (i + 1, column, "numerical", "input")
    for i, column in enumerate(numerical_features)
]

feature_config += [
    (len(numerical_features) + i + 1,
     column, "categorical", "input")
    for i, column in enumerate(categorical_features)
]

feature_config += [
    (len(feature_columns) + 1,
     target_column, "integer", "target")
]

feature_config_df = spark.createDataFrame(
    feature_config,
    [
        "feature_order",
        "feature_name",
        "feature_type",
        "feature_role"
    ]
)

feature_config_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(
        f"{CATALOG}.ml.feature_configuration"
    )

display(
    feature_config_df.orderBy("feature_order")
)

# COMMAND ----------

class_weight_df = spark.createDataFrame(
    [
        (int(cls), float(weight))
        for cls, weight in class_weights.items()
    ],
    ["class_label", "class_weight"]
)

class_weight_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(
        f"{CATALOG}.ml.class_weights"
    )

display(class_weight_df)

# COMMAND ----------

display(
    spark.sql(
        f"SHOW TABLES IN {CATALOG}.ml"
    )
)

# COMMAND ----------



# COMMAND ----------

# MAGIC %md
# MAGIC