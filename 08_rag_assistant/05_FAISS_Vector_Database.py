# Databricks notebook source
# MAGIC %pip install faiss-cpu

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import faiss
import numpy as np
import pandas as pd
import json
import os
import hashlib

from datetime import datetime, timezone
from pyspark.sql import functions as F

CONFIG_PATH = "/Volumes/logistics_catalog/rag/rag_artifacts/configurations/rag_config.json"

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

CATALOG = config["catalog"]
RAG_SCHEMA = config["schema"]
RAG_BASE_PATH = config["base_path"]

EMBEDDING_MODEL = config["embedding_model"]
EMBEDDING_DIMENSION = config["embedding_dimension"]

print("FAISS Version:", faiss.__version__)
print("Embedding Model:", EMBEDDING_MODEL)
print("Embedding Dimension:", EMBEDDING_DIMENSION)
print("Storage Path:", RAG_BASE_PATH)

# COMMAND ----------

embeddings_df = spark.table(
    f"{CATALOG}.{RAG_SCHEMA}.document_embeddings"
)

print("Total embeddings:", embeddings_df.count())

display(
    embeddings_df.select(
        "document_name",
        "chunk_number",
        "character_count",
        "embedding_dimension"
    )
)

# COMMAND ----------

from pyspark.sql.window import Window

heading_texts = [
    "Delivery attempts and unsuccessful delivery",
    "Records and accountability",
    "Incident prioritization and reassessment",
    "Supplier continuity and communication",
    "Carrier coordination and trip records",
    "Opening and closing stock reconciliation"
]

window_spec = Window.partitionBy(
    "document_id"
).orderBy("chunk_number")

prepared_df = (
    embeddings_df

    .withColumn(
        "is_heading",
        F.trim(F.col("chunk_text")).isin(heading_texts)
    )

    .withColumn(
        "previous_heading",
        F.lag(
            F.when(
                F.col("is_heading"),
                F.col("chunk_text")
            )
        ).over(window_spec)
    )

    .withColumn(
        "next_is_heading",
        F.lead("is_heading").over(window_spec)
    )
)

heading_count = prepared_df.filter(
    F.col("is_heading")
).count()

invalid_headings = prepared_df.filter(
    F.col("is_heading") &
    (
        F.col("next_is_heading").isNull() |
        F.col("next_is_heading")
    )
).count()

print("Standalone headings:", heading_count)

assert heading_count == 10, "Review detected headings"
assert invalid_headings == 0, "Review heading positions"

index_df = (
    prepared_df
    .filter(~F.col("is_heading"))
    .drop("is_heading", "next_is_heading")
    .orderBy("document_name", "chunk_number")
)

print("Total original embeddings:", embeddings_df.count())
print("Embeddings selected for FAISS:", index_df.count())

# COMMAND ----------

embedding_pdf = index_df.toPandas()

print("Total records:", len(embedding_pdf))

print("DataFrame shape:", embedding_pdf.shape)

display(
    embedding_pdf[
        [
            "document_name",
            "chunk_number",
            "previous_heading",
            "embedding_dimension"
        ]
    ].head(10)
)

# COMMAND ----------

embedding_matrix = np.ascontiguousarray(
    np.stack(embedding_pdf["embedding"].to_list()),
    dtype=np.float32
)

print("Embedding Matrix Shape:", embedding_matrix.shape)
print("Data Type:", embedding_matrix.dtype)
print("Total Vectors:", embedding_matrix.shape[0])
print("Vector Dimension:", embedding_matrix.shape[1])

# COMMAND ----------

print("NaN values:", np.isnan(embedding_matrix).sum())

print("Infinite values:", np.isinf(embedding_matrix).sum())

vector_norms = np.linalg.norm(
    embedding_matrix,
    axis=1
)

print("Zero vectors:", np.sum(vector_norms == 0))

assert embedding_matrix.shape[1] == EMBEDDING_DIMENSION

assert np.isfinite(embedding_matrix).all()

assert np.all(vector_norms > 0)

assert embedding_pdf["chunk_id"].is_unique

assert embedding_pdf["embedding_model"].eq(
    EMBEDDING_MODEL
).all()

print("All embedding quality validations passed")

# COMMAND ----------

faiss.normalize_L2(embedding_matrix)

normalized_norms = np.linalg.norm(
    embedding_matrix,
    axis=1
)

print("Minimum norm:", normalized_norms.min())
print("Maximum norm:", normalized_norms.max())
print("Average norm:", normalized_norms.mean())

assert np.allclose(
    normalized_norms,
    1.0,
    atol=1e-5
)

print("Vector normalization completed successfully")

# COMMAND ----------

dimension = embedding_matrix.shape[1]

faiss_index = faiss.IndexFlatIP(dimension)

faiss_index.add(embedding_matrix)

print("=" * 50)

print("FAISS VECTOR DATABASE CREATED")

print("=" * 50)

print("Index Type:", type(faiss_index).__name__)

print("Total Indexed Vectors:", faiss_index.ntotal)

print("Vector Dimension:", faiss_index.d)

print("Is Trained:", faiss_index.is_trained)

print("Similarity Metric: Cosine Similarity")

print("Memory Usage (KB):",
      round(embedding_matrix.nbytes / 1024, 2))

# COMMAND ----------

metadata = []

for vector_id, row in embedding_pdf.iterrows():

    metadata.append({

        "vector_id": int(vector_id),

        "chunk_id": row["chunk_id"],

        "document_id": row["document_id"],

        "document_name": row["document_name"],

        "document_type": row["document_type"],

        "document_path": row["document_path"],

        "chunk_number": int(row["chunk_number"]),

        "chunk_text": row["chunk_text"],

        "section_heading": (
            row["previous_heading"]
            if pd.notna(row["previous_heading"])
            else None
        ),

        "chunk_hash": row["chunk_hash"],

        "character_count": int(row["character_count"]),

        "word_count": int(row["word_count"])

    })

assert len(metadata) == faiss_index.ntotal

print("Metadata records:", len(metadata))

print(json.dumps(metadata[0], indent=4))

# COMMAND ----------

FAISS_INDEX_PATH = (
    f"{RAG_BASE_PATH}/faiss_index/logistics_policy.index"
)

METADATA_PATH = (
    f"{RAG_BASE_PATH}/metadata/chunk_metadata.json"
)

INDEX_CONFIG_PATH = (
    f"{RAG_BASE_PATH}/configurations/index_config.json"
)

print("FAISS Index Path:", FAISS_INDEX_PATH)

print("Metadata Path:", METADATA_PATH)

print("Index Configuration Path:", INDEX_CONFIG_PATH)

# COMMAND ----------

serialized_index = faiss.serialize_index(faiss_index)

index_bytes = serialized_index.tobytes()

with open(FAISS_INDEX_PATH, "wb") as file:

    file.write(index_bytes)

print("FAISS index saved successfully")

print("File size (KB):",
      round(len(index_bytes) / 1024, 2))

# COMMAND ----------

metadata_bytes = json.dumps(
    metadata,
    indent=4,
    ensure_ascii=False
).encode("utf-8")

with open(METADATA_PATH, "wb") as file:

    file.write(metadata_bytes)

print("Metadata saved successfully")

print("Total metadata records:", len(metadata))

# COMMAND ----------

index_config = {

    "index_name": "logistics_policy_index",

    "index_type": "IndexFlatIP",

    "embedding_model": EMBEDDING_MODEL,

    "embedding_dimension": int(faiss_index.d),

    "total_vectors": int(faiss_index.ntotal),

    "similarity_metric": "Cosine Similarity",

    "normalization": "L2",

    "index_path": FAISS_INDEX_PATH,

    "metadata_path": METADATA_PATH,

    "index_sha256": hashlib.sha256(
        index_bytes
    ).hexdigest(),

    "metadata_sha256": hashlib.sha256(
        metadata_bytes
    ).hexdigest(),

    "created_timestamp": datetime.now(
        timezone.utc
    ).isoformat()

}

with open(INDEX_CONFIG_PATH, "w") as file:

    json.dump(index_config, file, indent=4)

print("Index configuration saved successfully")

print(json.dumps(index_config, indent=4))

# COMMAND ----------

display(
    dbutils.fs.ls(
        f"{RAG_BASE_PATH}/faiss_index/"
    )
)

display(
    dbutils.fs.ls(
        f"{RAG_BASE_PATH}/metadata/"
    )
)

display(
    dbutils.fs.ls(
        f"{RAG_BASE_PATH}/configurations/"
    )
)

# COMMAND ----------

with open(INDEX_CONFIG_PATH, "r") as file:
    saved_config = json.load(file)

with open(FAISS_INDEX_PATH, "rb") as file:
    saved_index_bytes = file.read()

with open(METADATA_PATH, "rb") as file:
    saved_metadata_bytes = file.read()

assert hashlib.sha256(
    saved_index_bytes
).hexdigest() == saved_config["index_sha256"]

assert hashlib.sha256(
    saved_metadata_bytes
).hexdigest() == saved_config["metadata_sha256"]

loaded_index = faiss.deserialize_index(
    np.frombuffer(
        saved_index_bytes,
        dtype=np.uint8
    ).copy()
)

loaded_metadata = json.loads(
    saved_metadata_bytes.decode("utf-8")
)

assert loaded_index.ntotal == len(loaded_metadata)

assert loaded_index.d == EMBEDDING_DIMENSION

print("FAISS index reloaded successfully")

print("Total vectors:", loaded_index.ntotal)

print("Vector dimension:", loaded_index.d)

print("Metadata records:", len(loaded_metadata))

# COMMAND ----------

test_vector = embedding_matrix[0:1].copy()

scores, indices = loaded_index.search(
    test_vector,
    5
)

assert np.isclose(scores[0][0], 1.0, atol=1e-5)

print("FAISS SIMILARITY SEARCH TEST")
print("=" * 60)

for rank, (idx, score) in enumerate(
    zip(indices[0], scores[0]),
    start=1
):

    record = loaded_metadata[int(idx)]

    print("Rank:", rank)

    print("Document:", record["document_name"])

    print("Chunk Number:", record["chunk_number"])

    print("Similarity Score:", round(float(score), 4))

    print("Content:", record["chunk_text"][:150])

    print("-" * 60)

# COMMAND ----------

