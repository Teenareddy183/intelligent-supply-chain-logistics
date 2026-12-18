# Databricks notebook source
from pyspark.sql import functions as F
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

CATALOG = "logistics_catalog"

df = spark.table(
    f"{CATALOG}.ml.shipment_training_dataset"
)

print("Total records:", df.count())
print("Total columns:", len(df.columns))

# COMMAND ----------

# MAGIC %md
# MAGIC On-time vs delayed shipments

# COMMAND ----------

target_distribution = (
    df.groupBy("is_delayed")
    .count()
    .orderBy("is_delayed")
    .toPandas()
)

target_distribution["status"] = (
    target_distribution["is_delayed"].map({
        0: "On Time",
        1: "Delayed"
    })
)

plt.figure(figsize=(7, 5))

plt.pie(
    target_distribution["count"],
    labels=target_distribution["status"],
    autopct="%1.2f%%",
    colors=["#2E8B57", "#E76F51"],
    startangle=90
)

plt.title("Shipment Delivery Status Distribution")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Create a reusable delay analysis function

# COMMAND ----------

def delay_analysis(data, column):

    return (
        data.groupBy(column)
        .agg(
            F.count("*").alias("total_shipments"),

            F.sum("is_delayed").alias(
                "delayed_shipments"
            ),

            F.round(
                F.avg("is_delayed") * 100, 2
            ).alias("delay_rate")
        )
        .orderBy(F.desc("delay_rate"))
    )

# COMMAND ----------

carrier_analysis = delay_analysis(
    df, "carrier_id"
)

display(carrier_analysis)

# COMMAND ----------

carrier_pd = carrier_analysis.toPandas()

plt.figure(figsize=(12, 5))

plt.bar(
    carrier_pd["carrier_id"],
    carrier_pd["delay_rate"],
    color="steelblue"
)

plt.axhline(
    y=24.46,
    color="red",
    linestyle="--",
    label="Overall Delay Rate"
)

plt.title("Delivery Delay Rate by Carrier")
plt.xlabel("Carrier ID")
plt.ylabel("Delay Rate (%)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Distance-based delay analysis
# MAGIC  – Create distance categories

# COMMAND ----------

distance_df = df.withColumn(
    "distance_category",

    F.when(
        F.col("distance_km") <= 100,
        "Short (0-100 km)"
    )
    .when(
        F.col("distance_km") <= 500,
        "Medium (101-500 km)"
    )
    .when(
        F.col("distance_km") <= 1000,
        "Long (501-1000 km)"
    )
    .otherwise(
        "Very Long (1000+ km)"
    )
)

distance_analysis = delay_analysis(
    distance_df,
    "distance_category"
)

display(distance_analysis)

# COMMAND ----------

distance_pd = distance_analysis.toPandas()

plt.figure(figsize=(10, 5))

plt.bar(
    distance_pd["distance_category"],
    distance_pd["delay_rate"],
    color="darkorange"
)

plt.title("Shipment Delay Rate by Distance")
plt.xlabel("Distance Category")
plt.ylabel("Delay Rate (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Shipping priority analysis

# COMMAND ----------

priority_analysis = delay_analysis(
    df,
    "shipping_priority"
)

display(priority_analysis)

priority_pd = priority_analysis.toPandas()

plt.figure(figsize=(7, 5))

plt.bar(
    priority_pd["shipping_priority"],
    priority_pd["delay_rate"],
    color="teal"
)

plt.title("Delivery Delay Rate by Shipping Priority")
plt.xlabel("Shipping Priority")
plt.ylabel("Delay Rate (%)")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Delivery type analysis

# COMMAND ----------

delivery_analysis = delay_analysis(
    df,
    "delivery_type"
)

display(delivery_analysis)

delivery_pd = delivery_analysis.toPandas()

plt.figure(figsize=(7, 5))

plt.bar(
    delivery_pd["delivery_type"],
    delivery_pd["delay_rate"],
    color="purple"
)

plt.title("Delay Rate by Delivery Type")
plt.xlabel("Delivery Type")
plt.ylabel("Delay Rate (%)")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Vehicle performance analysis

# COMMAND ----------

vehicle_analysis = delay_analysis(
    df,
    "vehicle_type"
)

display(vehicle_analysis)

vehicle_pd = vehicle_analysis.toPandas()

plt.figure(figsize=(9, 5))

plt.bar(
    vehicle_pd["vehicle_type"],
    vehicle_pd["delay_rate"],
    color="cornflowerblue"
)

plt.title("Delay Rate by Vehicle Type")
plt.xlabel("Vehicle Type")
plt.ylabel("Delay Rate (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Supplier performance analysis

# COMMAND ----------

supplier_analysis = delay_analysis(
    df,
    "supplier_type"
)

display(supplier_analysis)

# COMMAND ----------

# MAGIC %md
# MAGIC Top 10 suppliers by delay rate

# COMMAND ----------

supplier_performance = (
    delay_analysis(df, "supplier_id")
    .filter(F.col("total_shipments") >= 20)
    .limit(10)
)

display(supplier_performance)

supplier_pd = supplier_performance.toPandas()

plt.figure(figsize=(10, 5))

plt.barh(
    supplier_pd["supplier_id"],
    supplier_pd["delay_rate"],
    color="salmon"
)

plt.gca().invert_yaxis()
plt.title("Top 10 Suppliers by Delay Rate")
plt.xlabel("Delay Rate (%)")
plt.ylabel("Supplier ID")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC 3.10 Warehouse performance analysis

# COMMAND ----------

warehouse_analysis = delay_analysis(
    df,
    "warehouse_id"
)

display(warehouse_analysis)

warehouse_pd = warehouse_analysis.toPandas()

plt.figure(figsize=(12, 5))

plt.bar(
    warehouse_pd["warehouse_id"],
    warehouse_pd["delay_rate"],
    color="seagreen"
)

plt.title("Shipment Delay Rate by Warehouse")
plt.xlabel("Warehouse ID")
plt.ylabel("Delay Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC 3.11 Monthly shipment delay trends

# COMMAND ----------

monthly_df = df.withColumn(
    "shipment_month",
    F.date_format("shipment_date", "yyyy-MM")
)

monthly_analysis = (
    delay_analysis(monthly_df, "shipment_month")
    .orderBy("shipment_month")
)

display(monthly_analysis)

monthly_pd = monthly_analysis.toPandas()

plt.figure(figsize=(11, 5))

plt.plot(
    monthly_pd["shipment_month"],
    monthly_pd["delay_rate"],
    marker="o",
    linewidth=2
)

plt.title("Monthly Shipment Delay Trend")
plt.xlabel("Shipment Month")
plt.ylabel("Delay Rate (%)")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC 3.12 Numerical feature correlation analysis

# COMMAND ----------

numerical_columns = [
    "distance_km",
    "estimated_transit_hours",
    "capacity_kg",
    "warehouse_capacity",
    "total_order_value",
    "total_order_quantity",
    "unique_products",
    "total_order_items",
    "order_supplier_count",
    "is_delayed"
]

numerical_pd = df.select(
    *numerical_columns
).toPandas()

correlation = numerical_pd.corr()

display(
    correlation[["is_delayed"]]
    .sort_values(
        "is_delayed",
        ascending=False
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC  Correlation heatmap

# COMMAND ----------

plt.figure(figsize=(12, 9))

plt.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):

        plt.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

plt.title("ML Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC 3.13 Compare delayed and on-time shipment characteristics

# COMMAND ----------

display(
    df.groupBy("is_delayed")
    .agg(
        F.count("*").alias("total_shipments"),

        F.round(
            F.avg("distance_km"), 2
        ).alias("avg_distance_km"),

        F.round(
            F.avg("estimated_transit_hours"), 2
        ).alias("avg_estimated_transit_hours"),

        F.round(
            F.avg("total_order_value"), 2
        ).alias("avg_order_value"),

        F.round(
            F.avg("total_order_quantity"), 2
        ).alias("avg_order_quantity"),

        F.round(
            F.avg("capacity_kg"), 2
        ).alias("avg_vehicle_capacity")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC