# Databricks notebook source
# MAGIC %pip install langchain-text-splitters
# MAGIC

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import re
import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pyspark.sql import functions as F

CONFIG_PATH = "/Volumes/logistics_catalog/rag/rag_artifacts/configurations/rag_config.json"

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

CATALOG = config["catalog"]
RAG_SCHEMA = config["schema"]

CHUNK_SIZE = config["chunk_size"]
CHUNK_OVERLAP = config["chunk_overlap"]

print("Chunk Size:", CHUNK_SIZE)
print("Chunk Overlap:", CHUNK_OVERLAP)

# COMMAND ----------

documents_df = spark.table(
    f"{CATALOG}.{RAG_SCHEMA}.policy_documents"
)

display(
    documents_df.select(
        "document_name",
        "word_count",
        "character_count"
    )
)

# COMMAND ----------

def clean_text(text):

    # Standardize line breaks
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unnecessary spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove null characters
    text = text.replace("\x00", "")

    return text.strip()

# COMMAND ----------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ],
    add_start_index=True
)

print("Recursive text splitter initialized successfully")

# COMMAND ----------

documents = documents_df.collect()

chunk_records = []

for doc in documents:

    cleaned_text = clean_text(doc["document_text"])

    chunks = text_splitter.create_documents(
        [cleaned_text]
    )

    for index, chunk in enumerate(chunks, start=1):

        chunk_text = chunk.page_content

        chunk_hash = hashlib.sha256(
            chunk_text.encode("utf-8")
        ).hexdigest()

        chunk_id = hashlib.sha256(
            f"{doc['document_id']}_{index}_{chunk_hash}".encode()
        ).hexdigest()

        chunk_records.append({

            "chunk_id": chunk_id,

            "document_id": doc["document_id"],

            "document_name": doc["document_name"],

            "document_type": doc["document_type"],

            "document_path": doc["document_path"],

            "document_hash": doc["document_hash"],

            "chunk_number": index,

            "chunk_text": chunk_text,

            "chunk_hash": chunk_hash,

            "start_index": chunk.metadata["start_index"],

            "character_count": len(chunk_text),

            "word_count": len(chunk_text.split())

        })

    print(
        doc["document_name"],
        "→",
        len(chunks),
        "chunks"
    )

print("-" * 60)

print("Total documents:", len(documents))
print("Total chunks generated:", len(chunk_records))

# COMMAND ----------

chunks_df = spark.createDataFrame(chunk_records)

chunks_df = chunks_df.withColumn(
    "chunk_created_timestamp",
    F.current_timestamp()
)

chunks_df = chunks_df.select(
    "chunk_id",
    "document_id",
    "document_name",
    "document_type",
    "document_path",
    "document_hash",
    "chunk_number",
    "chunk_text",
    "chunk_hash",
    "start_index",
    "character_count",
    "word_count",
    "chunk_created_timestamp"
)

display(chunks_df)

# COMMAND ----------

chunks_df = spark.createDataFrame(chunk_records)

chunks_df = chunks_df.withColumn(
    "chunk_created_timestamp",
    F.current_timestamp()
)

chunks_df = chunks_df.select(
    "chunk_id",
    "document_id",
    "document_name",
    "document_type",
    "document_path",
    "document_hash",
    "chunk_number",
    "chunk_text",
    "chunk_hash",
    "start_index",
    "character_count",
    "word_count",
    "chunk_created_timestamp"
)

display(chunks_df)

# COMMAND ----------

display(
    chunks_df.agg(

        F.count("*").alias("total_chunks"),

        F.countDistinct("chunk_id").alias(
            "unique_chunks"
        ),

        F.countDistinct("document_id").alias(
            "total_documents"
        ),

        F.min("character_count").alias(
            "minimum_chunk_size"
        ),

        F.max("character_count").alias(
            "maximum_chunk_size"
        ),

        F.round(
            F.avg("character_count"), 2
        ).alias("average_chunk_size"),

        F.sum(
            F.when(
                F.col("character_count") == 0, 1
            ).otherwise(0)
        ).alias("empty_chunks"),

        F.sum(
            F.when(
                F.col("character_count") > CHUNK_SIZE, 1
            ).otherwise(0)
        ).alias("oversized_chunks")
    )
)

# COMMAND ----------

CHUNK_TABLE = f"{CATALOG}.{RAG_SCHEMA}.document_chunks"

chunks_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(CHUNK_TABLE)

print("Document chunks stored successfully")
print("Table:", CHUNK_TABLE)

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     document_name,
# MAGIC     COUNT(*) AS total_chunks,
# MAGIC     MIN(character_count) AS min_chunk_size,
# MAGIC     MAX(character_count) AS max_chunk_size,
# MAGIC     ROUND(AVG(character_count), 2) AS avg_chunk_size,
# MAGIC     ROUND(AVG(word_count), 2) AS avg_words
# MAGIC FROM logistics_catalog.rag.document_chunks
# MAGIC GROUP BY document_name
# MAGIC ORDER BY document_name

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     document_name,
# MAGIC     chunk_number,
# MAGIC     character_count,
# MAGIC     chunk_text
# MAGIC FROM logistics_catalog.rag.document_chunks
# MAGIC ORDER BY document_name, chunk_number
# MAGIC LIMIT 10

# COMMAND ----------

