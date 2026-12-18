# Databricks notebook source
# MAGIC %pip install faiss-cpu langchain-text-splitters

# COMMAND ----------

import faiss
import numpy as np
import pandas as pd
import os
import json
import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pyspark.sql import functions as F
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

print("FAISS Version:", faiss.__version__)
print("NumPy Version:", np.__version__)
print("All libraries imported successfully")

# COMMAND ----------

# MAGIC %md
# MAGIC checking endpoints

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

endpoints = list(w.serving_endpoints.list())

print("Total endpoints:", len(endpoints))

for endpoint in endpoints:
    print(endpoint.name)

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC WITH embedding_test AS (
# MAGIC     SELECT ai_embed(
# MAGIC         'What should be done when a shipment is delayed?',
# MAGIC         'databricks-qwen3-embedding-0-6b',
# MAGIC         map('output_dimension', '1024')
# MAGIC     ) AS embedding
# MAGIC )
# MAGIC
# MAGIC SELECT
# MAGIC     size(embedding:response::ARRAY<FLOAT>) AS embedding_dimension,
# MAGIC     embedding:error_message::STRING AS error_message
# MAGIC FROM embedding_test

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT ai_query(
# MAGIC     'system.ai.gpt-oss-20b',
# MAGIC     'What is supply chain management? Answer in one sentence.'
# MAGIC ) AS response

# COMMAND ----------

# Catalog and schema
CATALOG = "logistics_catalog"
RAG_SCHEMA = "rag"
RAG_VOLUME = "rag_artifacts"

# Storage path
RAG_BASE_PATH = f"/Volumes/{CATALOG}/{RAG_SCHEMA}/{RAG_VOLUME}"

# Model endpoints
EMBEDDING_MODEL = "databricks-qwen3-embedding-0-6b"
LLM_MODEL = "databricks-gpt-oss-20b"

# Future custom serving endpoint
RAG_ENDPOINT = "logistics-rag-endpoint"

# Chunking configuration
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Embedding configuration
EMBEDDING_DIMENSION = 1024

# Retrieval configuration
TOP_K = 5
FINAL_TOP_K = 3

# FAISS configuration
FAISS_INDEX_TYPE = "IndexFlatIP"

print("RAG configuration initialized successfully")

# COMMAND ----------

folders = [
    "faiss_index",
    "metadata",
    "configurations",
    "evaluation"
]

for folder in folders:

    folder_path = f"{RAG_BASE_PATH}/{folder}"

    dbutils.fs.mkdirs(folder_path)

    print("Created:", folder_path)

# COMMAND ----------

display(dbutils.fs.ls(RAG_BASE_PATH))

# COMMAND ----------

# MAGIC %md
# MAGIC Save the configuration

# COMMAND ----------

rag_config = {
    "catalog": CATALOG,
    "schema": RAG_SCHEMA,
    "volume": RAG_VOLUME,
    "base_path": RAG_BASE_PATH,
    "embedding_model": EMBEDDING_MODEL,
    "llm_model": LLM_MODEL,
    "rag_endpoint": RAG_ENDPOINT,
    "chunk_size": CHUNK_SIZE,
    "chunk_overlap": CHUNK_OVERLAP,
    "embedding_dimension": EMBEDDING_DIMENSION,
    "top_k": TOP_K,
    "final_top_k": FINAL_TOP_K,
    "faiss_index_type": FAISS_INDEX_TYPE
}

config_path = f"{RAG_BASE_PATH}/configurations/rag_config.json"

with open(config_path, "w") as file:
    json.dump(rag_config, file, indent=4)

print("Configuration saved successfully")

# COMMAND ----------

