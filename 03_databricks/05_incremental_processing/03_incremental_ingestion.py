# Databricks notebook source
from pyspark.sql import functions as F

base_path = "/Volumes/logistics_catalog/bronze/logistics_files"

incoming_path = f"{base_path}/incoming/shipments"

checkpoint_path = f"{base_path}/checkpoints/shipments"

schema_path = f"{base_path}/schema_locations/shipments"

target_table = "logistics_catalog.bronze.shipments"

for path in [incoming_path, checkpoint_path, schema_path]:
    dbutils.fs.mkdirs(path)

print("Incremental ingestion folders created successfully.")

# COMMAND ----------

new_shipments = (
    spark.table(target_table)
    .filter(F.col("shipment_status") == "Delivered")
    .dropDuplicates(["shipment_id"])
    .orderBy("shipment_id")
    .limit(10)
    .drop(
        "_source_file",
        "_ingestion_timestamp",
        "_ingestion_date",
        "_ingestion_type"
    )
    .withColumn(
        "shipment_id",
        F.concat(F.lit("SHP_INC_"), F.col("shipment_id"))
    )
    .withColumn("shipment_date", F.current_date().cast("string"))
    .withColumn(
        "expected_delivery_date",
        F.date_add(F.current_date(), 3).cast("string")
    )
    .withColumn("actual_delivery_date", F.lit(None).cast("string"))
    .withColumn("shipment_status", F.lit("In Transit"))
    .withColumn("delivery_status", F.lit("Pending"))
    .withColumn("estimated_transit_hours", F.lit("72"))
    .withColumn("actual_transit_hours", F.lit(None).cast("string"))
    .withColumn("delay_hours", F.lit(None).cast("string"))
    .withColumn("is_delayed", F.lit(None).cast("string"))
)

display(new_shipments)

# COMMAND ----------

(
    new_shipments.coalesce(1)
    .write
    .mode("append")
    .option("header", "true")
    .csv(f"{incoming_path}/batch_001")
)

print("New shipment batch generated successfully.")

# COMMAND ----------

before_count = spark.table(target_table).count()

print("Records before incremental ingestion:", before_count)

# COMMAND ----------

source_schema = new_shipments.schema

shipment_stream = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("header", "true")
    .option("cloudFiles.schemaLocation", schema_path)
    .option("cloudFiles.schemaEvolutionMode", "none")
    .option("recursiveFileLookup", "true")
    .schema(source_schema)
    .load(incoming_path)
    .withColumn("_source_file", F.col("_metadata.file_path"))
    .withColumn("_ingestion_timestamp", F.current_timestamp())
    .withColumn("_ingestion_date", F.current_date())
    .withColumn("_ingestion_type", F.lit("INCREMENTAL"))
)

# Match the existing Bronze table schema
target_columns = spark.table(target_table).columns

shipment_stream = shipment_stream.select(*target_columns)

shipment_stream.printSchema()

# COMMAND ----------

target_schema = spark.table(target_table).schema

target_fields = [
    (f.name, f.dataType.simpleString())
    for f in target_schema
]

stream_fields = [
    (f.name, f.dataType.simpleString())
    for f in shipment_stream.schema
]

print("Target columns:", len(target_fields))
print("Stream columns:", len(stream_fields))
print("Schema matches:", target_fields == stream_fields)

# COMMAND ----------

query = (
    shipment_stream.writeStream
    .format("delta")
    .outputMode("append")
    .option("checkpointLocation", checkpoint_path)
    .trigger(availableNow=True)
    .toTable(target_table)
)

query.awaitTermination()

print("Incremental ingestion completed successfully.")

# COMMAND ----------

after_count = spark.table(target_table).count()

print("Records before ingestion:", before_count)
print("Records after ingestion:", after_count)
print("New records ingested:", after_count - before_count)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     _ingestion_type,
# MAGIC     COUNT(*) AS record_count
# MAGIC FROM logistics_catalog.bronze.shipments
# MAGIC GROUP BY _ingestion_type;

# COMMAND ----------

# MAGIC %md
# MAGIC Vehicle event

# COMMAND ----------

from pyspark.sql import functions as F

base_path = "/Volumes/logistics_catalog/bronze/logistics_files"

event_path = f"{base_path}/event_stream/vehicle_events"
checkpoint_path = f"{base_path}/checkpoints/vehicle_events"
schema_path = f"{base_path}/schema_locations/vehicle_events"

target_table = "logistics_catalog.bronze.vehicle_events"

for path in [event_path, checkpoint_path, schema_path]:
    dbutils.fs.mkdirs(path)

print("Vehicle event ingestion setup completed.")

# COMMAND ----------

new_events = (
    spark.table("logistics_catalog.bronze.shipments")
    .filter(F.col("_ingestion_type") == "INCREMENTAL")
    .select(
        F.concat(
            F.lit("EVT_INC_"),
            F.col("shipment_id")
        ).alias("event_id"),

        F.col("shipment_id"),
        F.col("vehicle_id"),

        F.lit("VEHICLE_DEPARTED").alias("event_type"),
        F.lit("Recorded").alias("event_status"),

        F.concat(
            F.col("shipment_date"),
            F.lit(" 08:00:00")
        ).alias("event_timestamp"),

        F.concat(
            F.col("origin_city"),
            F.lit(" Logistics hub")
        ).alias("location"),

        F.col("origin_city").alias("city"),

        F.concat(
            F.lit("Vehicle departed at "),
            F.col("origin_city")
        ).alias("remarks"),

        F.lit("Simulated Kafka").alias("source_system")
    )
)

display(new_events)

print("New vehicle events:", new_events.count())

# COMMAND ----------

(
    new_events.coalesce(1)
    .write
    .format("json")
    .mode("append")
    .save(f"{event_path}/batch_001")
)

print("Simulated JSON events generated successfully.")

# COMMAND ----------

before_count = spark.table(target_table).count()

print("Vehicle events before ingestion:", before_count)

# COMMAND ----------

event_schema = new_events.schema

event_stream = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "json")
    .option("cloudFiles.schemaLocation", schema_path)
    .option("cloudFiles.schemaEvolutionMode", "none")
    .option("recursiveFileLookup", "true")
    .schema(event_schema)
    .load(event_path)
    .withColumn("_source_file", F.col("_metadata.file_path"))
    .withColumn("_ingestion_timestamp", F.current_timestamp())
    .withColumn("_ingestion_date", F.current_date())
    .withColumn("_ingestion_type", F.lit("EVENT"))
)

# Match the existing Bronze table columns
target_columns = spark.table(target_table).columns

event_stream = event_stream.select(*target_columns)

event_stream.printSchema()

# COMMAND ----------

target_fields = [
    (f.name, f.dataType.simpleString())
    for f in spark.table(target_table).schema
]

stream_fields = [
    (f.name, f.dataType.simpleString())
    for f in event_stream.schema
]

print("Target columns:", len(target_fields))
print("Stream columns:", len(stream_fields))
print("Schema matches:", target_fields == stream_fields)

assert target_fields == stream_fields, "Schema mismatch"

# COMMAND ----------

event_query = (
    event_stream.writeStream
    .format("delta")
    .outputMode("append")
    .option("checkpointLocation", checkpoint_path)
    .trigger(availableNow=True)
    .toTable(target_table)
)

event_query.awaitTermination()

print("Vehicle event ingestion completed successfully.")

# COMMAND ----------

after_count = spark.table(target_table).count()

print("Records before ingestion:", before_count)
print("Records after ingestion:", after_count)
print("New events ingested:", after_count - before_count)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     _ingestion_type,
# MAGIC     COUNT(*) AS record_count
# MAGIC FROM logistics_catalog.bronze.vehicle_events
# MAGIC GROUP BY _ingestion_type;

# COMMAND ----------

