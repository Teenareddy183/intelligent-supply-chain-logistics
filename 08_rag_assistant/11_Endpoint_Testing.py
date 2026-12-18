# Databricks notebook source
from databricks.sdk import WorkspaceClient

import requests
import json
import time
import pandas as pd

w = WorkspaceClient()

WORKSPACE_URL = w.config.host.rstrip("/")

ENDPOINT_NAME = "logistics-rag-endpoint"

INFERENCE_URL = (
    f"{WORKSPACE_URL}/serving-endpoints/"
    f"{ENDPOINT_NAME}/invocations"
)

print("Endpoint URL:", INFERENCE_URL)

# COMMAND ----------

def query_rag_endpoint(question):

    start_time = time.perf_counter()

    payload = {
        "dataframe_records": [
            {
                "question": question
            }
        ]
    }

    response = requests.post(
        INFERENCE_URL,
        headers=w.config.authenticate(),
        json=payload,
        timeout=180
    )

    print("HTTP Status Code:", response.status_code)

    if response.status_code != 200:

        print("Endpoint invocation failed")
        print(response.text)

        return None

    result = response.json()["predictions"][0]

    result["api_response_time"] = round(
        time.perf_counter() - start_time,
        4
    )

    result["sources"] = json.loads(result["sources"])

    return result

# COMMAND ----------

result = query_rag_endpoint(
    "How should a delayed shipment be escalated?"
)

if result:

    print(json.dumps(result, indent=4))

# COMMAND ----------

def display_response(result):

    if result is None:
        print("No response received")
        return

    print("=" * 75)
    print("INTELLIGENT LOGISTICS AI ASSISTANT")
    print("=" * 75)

    print("\nQUESTION\n")
    print(result["question"])

    print("\nANSWER\n")
    print(result["answer"])

    if result["sources"]:

        print("\nSOURCE REFERENCES\n")

        for source in result["sources"]:

            print(
                f"[{source['source_id']}] "
                f"{source['document_name']}"
            )

            print("Chunk:", source["chunk_number"])

            print(
                "Similarity:",
                source["similarity_score"]
            )

            print("-" * 50)

    print("\nPERFORMANCE METRICS\n")

    print("Status:", result["status"])
    print("LLM Called:", result["llm_called"])
    print("Retrieved Chunks:", result["retrieved_chunks"])
    print("Retrieval Time:", result["retrieval_time"])
    print("Generation Time:", result["generation_time"])
    print("API Response Time:", result["api_response_time"])

# COMMAND ----------

display_response(result)

# COMMAND ----------

warehouse_result = query_rag_endpoint(
    "What should warehouse staff do when damaged goods are received?"
)

display_response(warehouse_result)

# COMMAND ----------

negative_result = query_rag_endpoint(
    "How do I prepare chocolate cake?"
)

display_response(negative_result)

# COMMAND ----------

