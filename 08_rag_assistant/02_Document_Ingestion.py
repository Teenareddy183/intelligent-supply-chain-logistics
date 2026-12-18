# Databricks notebook source
import os
import json
import hashlib
from pathlib import Path

from pyspark.sql import functions as F

# COMMAND ----------

CONFIG_PATH = "/Volumes/logistics_catalog/rag/rag_artifacts/configurations/rag_config.json"

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

CATALOG = config["catalog"]
RAG_SCHEMA = config["schema"]

POLICY_PATH = "/Volumes/logistics_catalog/bronze/policy_documents/"

print("Configuration loaded successfully")
print("Catalog:", CATALOG)
print("Schema:", RAG_SCHEMA)
print("Policy path:", POLICY_PATH)

# COMMAND ----------

display(dbutils.fs.ls(POLICY_PATH))

# COMMAND ----------

def generate_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

# COMMAND ----------

documents = []

for file_path in sorted(Path(POLICY_PATH).rglob("*")):

    if file_path.is_file() and file_path.suffix.lower() == ".txt":

        content = file_path.read_text(
            encoding="utf-8-sig"
        )

        if not content.strip():
            raise ValueError(f"Empty document: {file_path.name}")

        document_id = generate_hash(str(file_path))

        document_hash = generate_hash(content)

        documents.append({

            "document_id": document_id,

            "document_name": file_path.name,

            "document_type": file_path.stem.replace(
                "_", " "
            ).title(),

            "document_path": str(file_path),

            "document_text": content,

            "document_hash": document_hash,

            "word_count": len(content.split()),

            "character_count": len(content)

        })

        print("Loaded:", file_path.name)

print("-" * 60)

print("Total documents loaded:", len(documents))

if not documents:
    raise ValueError("No TXT policy documents found")

# COMMAND ----------

documents_df = spark.createDataFrame(documents)

documents_df = documents_df.withColumn(
    "ingestion_timestamp",
    F.current_timestamp()
)

documents_df = documents_df.select(
    "document_id",
    "document_name",
    "document_type",
    "document_path",
    "document_text",
    "document_hash",
    "word_count",
    "character_count",
    "ingestion_timestamp"
)

display(documents_df)

# COMMAND ----------

display(
    documents_df.agg(

        F.count("*").alias("total_documents"),

        F.countDistinct("document_id").alias(
            "unique_document_ids"
        ),

        F.countDistinct("document_hash").alias(
            "unique_document_contents"
        ),

        F.sum(
            F.when(
                F.col("word_count") == 0, 1
            ).otherwise(0)
        ).alias("empty_documents"),

        F.sum("word_count").alias("total_words"),

        F.sum("character_count").alias("total_characters")
    )
)

# COMMAND ----------

DOCUMENT_TABLE = f"{CATALOG}.{RAG_SCHEMA}.policy_documents"

documents_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(DOCUMENT_TABLE)

print("Policy documents stored successfully")
print("Table:", DOCUMENT_TABLE)

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     document_name,
# MAGIC     document_type,
# MAGIC     word_count,
# MAGIC     character_count,
# MAGIC     ingestion_timestamp
# MAGIC FROM logistics_catalog.rag.policy_documents
# MAGIC ORDER BY document_name

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     document_name,
# MAGIC     LEFT(document_text, 300) AS document_preview
# MAGIC FROM logistics_catalog.rag.policy_documents

# COMMAND ----------

