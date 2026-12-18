# Databricks notebook source
# MAGIC %pip install faiss-cpu

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import faiss
import numpy as np
import pandas as pd
import json
import hashlib
import re
import time

CONFIG_PATH = "/Volumes/logistics_catalog/rag/rag_artifacts/configurations/rag_config.json"

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

RAG_BASE_PATH = config["base_path"]

EMBEDDING_MODEL = config["embedding_model"]
EMBEDDING_DIMENSION = config["embedding_dimension"]

TOP_K = config["top_k"]
FINAL_TOP_K = config["final_top_k"]

INDEX_CONFIG_PATH = (
    f"{RAG_BASE_PATH}/configurations/index_config.json"
)

with open(INDEX_CONFIG_PATH, "r") as file:
    index_config = json.load(file)

print("Embedding Model:", EMBEDDING_MODEL)
print("Embedding Dimension:", EMBEDDING_DIMENSION)
print("Initial Retrieval:", TOP_K)
print("Final Retrieval:", FINAL_TOP_K)

# COMMAND ----------

with open(index_config["index_path"], "rb") as file:
    index_bytes = file.read()

with open(index_config["metadata_path"], "rb") as file:
    metadata_bytes = file.read()

# Verify file integrity
assert hashlib.sha256(
    index_bytes
).hexdigest() == index_config["index_sha256"]

assert hashlib.sha256(
    metadata_bytes
).hexdigest() == index_config["metadata_sha256"]

# Load FAISS index
faiss_index = faiss.deserialize_index(
    np.frombuffer(
        index_bytes,
        dtype=np.uint8
    ).copy()
)

# Load metadata
metadata = json.loads(
    metadata_bytes.decode("utf-8")
)

assert faiss_index.ntotal == len(metadata)
assert faiss_index.d == EMBEDDING_DIMENSION
assert index_config["embedding_model"] == EMBEDDING_MODEL

print("FAISS database loaded successfully")
print("Total vectors:", faiss_index.ntotal)
print("Total metadata records:", len(metadata))
print("Vector dimension:", faiss_index.d)

# COMMAND ----------

def preprocess_query(question):

    if not isinstance(question, str):
        raise ValueError("Question must be a string")

    question = question.strip()

    question = re.sub(r"\s+", " ", question)

    if not question:
        raise ValueError("Question cannot be empty")

    return question

# COMMAND ----------

def generate_query_embedding(question):

    question = preprocess_query(question)

    result = spark.sql(
        f"""
        WITH generated AS (
            SELECT ai_embed(
                :question,
                '{EMBEDDING_MODEL}',
                map(
                    'output_dimension',
                    '{EMBEDDING_DIMENSION}'
                )
            ) AS result
        )

        SELECT
            result:response::ARRAY<FLOAT> AS embedding,
            result:error_message::STRING AS error_message

        FROM generated
        """,
        args={"question": question}
    ).first()

    if result["error_message"] is not None:
        raise ValueError(result["error_message"])

    if result["embedding"] is None:
        raise ValueError("Query embedding generation failed")

    query_vector = np.array(
        [result["embedding"]],
        dtype=np.float32
    )

    if query_vector.shape != (1, EMBEDDING_DIMENSION):
        raise ValueError("Incorrect embedding dimension")

    if not np.isfinite(query_vector).all():
        raise ValueError("Invalid embedding values")

    if np.linalg.norm(query_vector) == 0:
        raise ValueError("Zero embedding vector")

    # L2 normalization
    faiss.normalize_L2(query_vector)

    return query_vector

# COMMAND ----------

question = "What should I do if my shipment is delayed?"

query_vector = generate_query_embedding(question)

print("Question:", question)

print("Query vector shape:", query_vector.shape)

print("Data type:", query_vector.dtype)

print("Vector norm:", np.linalg.norm(query_vector))

print("First 10 values:", query_vector[0][:10])

# COMMAND ----------

scores, indices = faiss_index.search(
    query_vector,
    TOP_K
)

print("User Question:", question)

print("=" * 80)

for rank, (idx, score) in enumerate(
    zip(indices[0], scores[0]),
    start=1
):

    if idx == -1:
        continue

    record = metadata[int(idx)]

    print("Rank:", rank)

    print("Document:", record["document_name"])

    print("Chunk Number:", record["chunk_number"])

    print("Similarity Score:", round(float(score), 4))

    print("Section Heading:", record["section_heading"])

    print("Content:", record["chunk_text"])

    print("-" * 80)

# COMMAND ----------

def semantic_search(
    question,
    top_k=TOP_K,
    final_top_k=FINAL_TOP_K,
    min_score=None
):

    start_time = time.perf_counter()

    question = preprocess_query(question)

    # Generate question embedding
    query_vector = generate_query_embedding(question)

    # Retrieve nearest vectors
    scores, indices = faiss_index.search(
        query_vector,
        min(top_k, faiss_index.ntotal)
    )

    results = []

    seen_hashes = set()

    for idx, score in zip(indices[0], scores[0]):

        if idx == -1:
            continue

        score = float(score)

        # Optional relevance threshold
        if min_score is not None and score < min_score:
            continue

        record = metadata[int(idx)]

        # Remove duplicate content
        if record["chunk_hash"] in seen_hashes:
            continue

        seen_hashes.add(record["chunk_hash"])

        results.append({

            "rank": len(results) + 1,

            "vector_id": int(idx),

            "chunk_id": record["chunk_id"],

            "document_name": record["document_name"],

            "document_type": record["document_type"],

            "document_path": record["document_path"],

            "chunk_number": record["chunk_number"],

            "section_heading": record["section_heading"],

            "chunk_text": record["chunk_text"],

            "similarity_score": round(score, 4)

        })

        if len(results) >= final_top_k:
            break

    execution_time = time.perf_counter() - start_time

    return {

        "question": question,

        "total_results": len(results),

        "retrieval_time_seconds": round(execution_time, 4),

        "results": results

    }

# COMMAND ----------

def display_search_results(response):

    print("=" * 80)

    print("LOGISTICS SEMANTIC SEARCH")

    print("=" * 80)

    print("\nQuestion:", response["question"])

    print("Total results:", response["total_results"])

    print(
        "Retrieval time:",
        response["retrieval_time_seconds"],
        "seconds"
    )

    if not response["results"]:

        print("\nNo relevant policy information found.")
        return

    for result in response["results"]:

        print("\n" + "-" * 80)

        print("Rank:", result["rank"])

        print("Document:", result["document_name"])

        print("Chunk:", result["chunk_number"])

        print("Similarity:", result["similarity_score"])

        if result["section_heading"]:
            print("Section:", result["section_heading"])

        print("\nPolicy Content:\n")

        print(result["chunk_text"])

# COMMAND ----------

response = semantic_search(
    "Who should I contact if my package arrives late?"
)

display_search_results(response)

# COMMAND ----------

test_questions = [

    {
        "category": "Supplier",
        "question": "What are the responsibilities of suppliers?",
        "expected_document": "supplier_agreement.txt"
    },

    {
        "category": "Delivery",
        "question": "What happens when a delivery attempt fails?",
        "expected_document": "delivery_policy.txt"
    },

    {
        "category": "Warehouse",
        "question": "How should damaged inventory be handled?",
        "expected_document": "warehouse_sop.txt"
    },

    {
        "category": "Escalation",
        "question": "How should a delayed shipment be escalated?",
        "expected_document": "shipment_escalation_procedure.txt"
    },

    {
        "category": "Transportation",
        "question": "What responsibilities should vehicle drivers follow?",
        "expected_document": "transportation_guidelines.txt"
    },

    {
        "category": "Out of Scope",
        "question": "What is the capital of France?",
        "expected_document": None
    },

    {
        "category": "Out of Scope",
        "question": "How do I prepare chocolate cake?",
        "expected_document": None
    }

]

# COMMAND ----------

test_results = []

for test in test_questions:

    response = semantic_search(
        test["question"]
    )

    results = response["results"]

    retrieved_documents = [
        result["document_name"]
        for result in results
    ]

    expected = test["expected_document"]

    if expected is None:
        status = "REVIEW_THRESHOLD"

    elif expected in retrieved_documents:
        status = "PASS"

    else:
        status = "REVIEW"

    test_results.append({

        "category": test["category"],

        "question": test["question"],

        "expected_document": expected,

        "top_document": (
            results[0]["document_name"]
            if results else None
        ),

        "top_similarity": (
            results[0]["similarity_score"]
            if results else None
        ),

        "second_similarity": (
            results[1]["similarity_score"]
            if len(results) > 1 else None
        ),

        "third_similarity": (
            results[2]["similarity_score"]
            if len(results) > 2 else None
        ),

        "retrieval_time_seconds":
            response["retrieval_time_seconds"],

        "status": status

    })

test_results_df = pd.DataFrame(test_results)

display(test_results_df)

# COMMAND ----------

in_scope = test_results_df[
    test_results_df["category"] != "Out of Scope"
]

top1_accuracy = (
    in_scope["top_document"] ==
    in_scope["expected_document"]
).mean() * 100

top3_accuracy = (
    in_scope["status"] == "PASS"
).mean() * 100

print(
    "Top-1 Document Accuracy:",
    round(top1_accuracy, 2),
    "%"
)

print(
    "Top-3 Document Hit Rate:",
    round(top3_accuracy, 2),
    "%"
)

print(
    "Average Retrieval Time:",
    round(
        test_results_df["retrieval_time_seconds"].mean(),
        3
    ),
    "seconds"
)

# COMMAND ----------

SIMILARITY_THRESHOLD = 0.35

config["similarity_threshold"] = SIMILARITY_THRESHOLD

with open(CONFIG_PATH, "w") as file:
    json.dump(config, file, indent=4)

print("Similarity threshold saved successfully")
print("Threshold:", SIMILARITY_THRESHOLD)

# COMMAND ----------

def retrieve_policy_context(question):

    response = semantic_search(
        question=question,
        top_k=TOP_K,
        final_top_k=FINAL_TOP_K,
        min_score=SIMILARITY_THRESHOLD
    )

    if not response["results"]:

        response["status"] = "NO_RELEVANT_CONTEXT"

    else:

        response["status"] = "SUCCESS"

    return response

# COMMAND ----------

response = retrieve_policy_context(
    "How do I prepare chocolate cake?"
)

print("Question:", response["question"])
print("Status:", response["status"])
print("Retrieved chunks:", response["total_results"])

# COMMAND ----------

response = retrieve_policy_context(
    "How should a delayed shipment be escalated?"
)

display_search_results(response)

# COMMAND ----------

