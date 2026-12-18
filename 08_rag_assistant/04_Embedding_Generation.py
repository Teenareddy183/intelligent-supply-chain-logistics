# Databricks notebook source
import json
import numpy as np

from pyspark.sql import functions as F

CONFIG_PATH = "/Volumes/logistics_catalog/rag/rag_artifacts/configurations/rag_config.json"

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

CATALOG = config["catalog"]
RAG_SCHEMA = config["schema"]

EMBEDDING_MODEL = config["embedding_model"]
EMBEDDING_DIMENSION = config["embedding_dimension"]

CHUNK_TABLE = f"{CATALOG}.{RAG_SCHEMA}.document_chunks"

EMBEDDING_TABLE = f"{CATALOG}.{RAG_SCHEMA}.document_embeddings"

print("Embedding Model:", EMBEDDING_MODEL)
print("Embedding Dimension:", EMBEDDING_DIMENSION)
print("Source Table:", CHUNK_TABLE)
print("Target Table:", EMBEDDING_TABLE)

# COMMAND ----------

chunks_df = spark.table(CHUNK_TABLE)

print("Total chunks:", chunks_df.count())

display(
    chunks_df.select(
        "document_name",
        "chunk_number",
        "character_count",
        "word_count"
    ).orderBy(
        "document_name",
        "chunk_number"
    )
)

# COMMAND ----------

display(
    chunks_df.filter(
        F.col("character_count") < 100
    ).select(
        "document_name",
        "chunk_number",
        "character_count",
        "chunk_text"
    )
)

# COMMAND ----------

CACHE_TABLE = f"{CATALOG}.{RAG_SCHEMA}.embedding_cache"

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CACHE_TABLE}
(
    chunk_hash STRING,
    embedding_model STRING,
    embedding_dimension INT,
    embedding ARRAY<FLOAT>,
    embedding_timestamp TIMESTAMP
)
USING DELTA
""")

print("Embedding cache table created successfully")

# COMMAND ----------

existing_embeddings = (
    spark.table(CACHE_TABLE)
    .filter(
        (F.col("embedding_model") == EMBEDDING_MODEL) &
        (F.col("embedding_dimension") == EMBEDDING_DIMENSION)
    )
    .filter(
        F.size("embedding") == EMBEDDING_DIMENSION
    )
    .select("chunk_hash")
    .distinct()
)

pending_chunks = (
    chunks_df
    .select("chunk_hash", "chunk_text")
    .dropDuplicates(["chunk_hash"])
    .join(
        existing_embeddings,
        on="chunk_hash",
        how="left_anti"
    )
)

pending_count = pending_chunks.count()

print("Total document chunks:", chunks_df.count())
print("New embeddings required:", pending_count)

pending_chunks.createOrReplaceTempView(
    "pending_embedding_chunks"
)

# COMMAND ----------

if pending_count > 0:

    embedding_results = spark.sql(f"""
        WITH generated AS (
            SELECT
                chunk_hash,

                ai_embed(
                    chunk_text,
                    '{EMBEDDING_MODEL}',
                    map(
                        'output_dimension',
                        '{EMBEDDING_DIMENSION}'
                    )
                ) AS result

            FROM pending_embedding_chunks
        )

        SELECT
            chunk_hash,

            result:response::ARRAY<FLOAT>
                AS embedding,

            result:error_message::STRING
                AS error_message

        FROM generated
    """).collect()

    print("Embedding requests processed:",
          len(embedding_results))

else:

    embedding_results = []

    print("All embeddings are already available")

# COMMAND ----------

valid_embeddings = []
failed_embeddings = []

for row in embedding_results:

    vector = row["embedding"]

    if (
        vector is not None
        and len(vector) == EMBEDDING_DIMENSION
        and np.isfinite(vector).all()
        and np.linalg.norm(vector) > 0
    ):

        valid_embeddings.append((
            row["chunk_hash"],
            EMBEDDING_MODEL,
            EMBEDDING_DIMENSION,
            list(vector)
        ))

    else:

        failed_embeddings.append({
            "chunk_hash": row["chunk_hash"],
            "error": row["error_message"] or "Invalid vector"
        })

print("Successful embeddings:", len(valid_embeddings))
print("Failed embeddings:", len(failed_embeddings))

if valid_embeddings:

    new_embeddings_df = spark.createDataFrame(
        valid_embeddings,
        schema="""
            chunk_hash STRING,
            embedding_model STRING,
            embedding_dimension INT,
            embedding ARRAY<FLOAT>
        """
    ).withColumn(
        "embedding_timestamp",
        F.current_timestamp()
    )

    new_embeddings_df.createOrReplaceTempView(
        "new_policy_embeddings"
    )

    spark.sql(f"""
        MERGE INTO {CACHE_TABLE} AS target
        USING new_policy_embeddings AS source

        ON target.chunk_hash = source.chunk_hash
        AND target.embedding_model = source.embedding_model
        AND target.embedding_dimension = source.embedding_dimension

        WHEN MATCHED THEN UPDATE SET *

        WHEN NOT MATCHED THEN INSERT *
    """)

    print("Embedding cache updated successfully")

if failed_embeddings:

    display(spark.createDataFrame(failed_embeddings))

    raise ValueError(
        "Some embeddings failed. Rerun Cells 5–7 after resolving errors."
    )

# COMMAND ----------

embedding_cache = (
    spark.table(CACHE_TABLE)
    .filter(
        (F.col("embedding_model") == EMBEDDING_MODEL) &
        (F.col("embedding_dimension") == EMBEDDING_DIMENSION)
    )
)

document_embeddings_df = (
    chunks_df
    .join(
        embedding_cache,
        on="chunk_hash",
        how="left"
    )
    .select(
        "chunk_id",
        "document_id",
        "document_name",
        "document_type",
        "document_path",
        "chunk_number",
        "chunk_text",
        "chunk_hash",
        "character_count",
        "word_count",
        "embedding",
        "embedding_model",
        "embedding_dimension",
        "embedding_timestamp"
    )
)

print("Total embedding records:",
      document_embeddings_df.count())

# COMMAND ----------

embedding_quality = document_embeddings_df.agg(

    F.count("*").alias("total_records"),

    F.countDistinct("chunk_id").alias(
        "unique_chunks"
    ),

    F.countDistinct("document_id").alias(
        "total_documents"
    ),

    F.sum(
        F.when(
            F.col("embedding").isNull(), 1
        ).otherwise(0)
    ).alias("null_embeddings"),

    F.min(
        F.size("embedding")
    ).alias("minimum_dimension"),

    F.max(
        F.size("embedding")
    ).alias("maximum_dimension"),

    F.sum(
        F.when(
            F.col("embedding").isNull() |
            (F.size("embedding") != EMBEDDING_DIMENSION),
            1
        ).otherwise(0)
    ).alias("invalid_embeddings")
)

display(embedding_quality)

# COMMAND ----------

quality = embedding_quality.first()

if (
    quality["invalid_embeddings"] == 0
    and quality["total_records"] == chunks_df.count()
    and quality["unique_chunks"] == quality["total_records"]
    and quality["total_records"] > 0
):

    document_embeddings_df.write \
        .format("delta") \
        .mode("overwrite") \
        .option("overwriteSchema", "true") \
        .saveAsTable(EMBEDDING_TABLE)

    print("Document embeddings stored successfully")

    print("Table:", EMBEDDING_TABLE)

else:

    raise ValueError(
        "Embedding validation failed. Table was not overwritten."
    )

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     document_name,
# MAGIC     chunk_number,
# MAGIC     LEFT(chunk_text, 100) AS text_preview,
# MAGIC     embedding_model,
# MAGIC     SIZE(embedding) AS vector_dimension,
# MAGIC     SLICE(embedding, 1, 5) AS vector_preview
# MAGIC
# MAGIC FROM logistics_catalog.rag.document_embeddings
# MAGIC
# MAGIC ORDER BY document_name, chunk_number
# MAGIC
# MAGIC LIMIT 10

# COMMAND ----------

