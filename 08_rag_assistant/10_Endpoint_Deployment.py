# Databricks notebook source
from databricks.sdk import WorkspaceClient
import requests
import json
import time

w = WorkspaceClient()

WORKSPACE_URL = w.config.host.rstrip("/")

ENDPOINT_NAME = "logistics-rag-endpoint"

MODEL_NAME = "logistics_catalog.rag.logistics_rag_model"

MODEL_VERSION = "1"

print("Workspace:", WORKSPACE_URL)
print("Endpoint Name:", ENDPOINT_NAME)
print("Model Name:", MODEL_NAME)
print("Model Version:", MODEL_VERSION)

# COMMAND ----------

existing_endpoints = list(
    w.serving_endpoints.list()
)

endpoint_names = [
    endpoint.name
    for endpoint in existing_endpoints
]

if ENDPOINT_NAME in endpoint_names:

    print("Endpoint already exists")

else:

    print("Endpoint available for creation")

# COMMAND ----------

endpoint_config = {

    "name": ENDPOINT_NAME,

    "config": {

        "served_entities": [

            {

                "name": "logistics-rag-v1",

                "entity_name": MODEL_NAME,

                "entity_version": MODEL_VERSION,

                "workload_type": "CPU",

                "workload_size": "Small",

                "scale_to_zero_enabled": True

            }

        ],

        "traffic_config": {

            "routes": [

                {

                    "served_entity_name": "logistics-rag-v1",

                    "traffic_percentage": 100

                }

            ]

        }

    }

}

print(json.dumps(endpoint_config, indent=4))

# COMMAND ----------

CREATE_URL = (
    f"{WORKSPACE_URL}/api/2.0/serving-endpoints"
)

if ENDPOINT_NAME not in endpoint_names:

    response = requests.post(

        CREATE_URL,

        headers=w.config.authenticate(),

        json=endpoint_config,

        timeout=60

    )

    if response.status_code in [200, 201, 202]:

        print("=" * 60)

        print("ENDPOINT CREATION REQUEST SUCCESSFUL")

        print("=" * 60)

        print("Endpoint:", ENDPOINT_NAME)

        print("Deployment initiated")

    else:

        print("Endpoint creation failed")

        print("Status Code:", response.status_code)

        print(response.text)

else:

    print("Endpoint already exists. Skipping creation.")

# COMMAND ----------

STATUS_URL = (
    f"{WORKSPACE_URL}/api/2.0/"
    f"serving-endpoints/{ENDPOINT_NAME}"
)

response = requests.get(

    STATUS_URL,

    headers=w.config.authenticate(),

    timeout=30

)

response.raise_for_status()

endpoint_details = response.json()

print("Endpoint Name:", endpoint_details["name"])

print(
    "Ready Status:",
    endpoint_details["state"]["ready"]
)

print(
    "Configuration Status:",
    endpoint_details["state"]["config_update"]
)

# COMMAND ----------

for attempt in range(1, 41):

    response = requests.get(

        STATUS_URL,

        headers=w.config.authenticate(),

        timeout=30

    )

    response.raise_for_status()

    endpoint = response.json()

    ready_status = endpoint["state"]["ready"]

    config_status = endpoint["state"]["config_update"]

    print(
        f"Check {attempt} | "
        f"Ready: {ready_status} | "
        f"Config: {config_status}"
    )

    if config_status == "UPDATE_FAILED":

        print("Deployment failed. Check endpoint logs.")
        break

    if (
        ready_status == "READY"
        and config_status == "NOT_UPDATING"
    ):

        print("\nRAG ENDPOINT DEPLOYED SUCCESSFULLY")
        break

    time.sleep(30)

else:

    print("Deployment is still pending. Check Serving UI.")

# COMMAND ----------

INFERENCE_URL = (
    f"{WORKSPACE_URL}/serving-endpoints/"
    f"{ENDPOINT_NAME}/invocations"
)

print("RAG REST API Endpoint:")
print(INFERENCE_URL)

# COMMAND ----------

payload = {

    "dataframe_records": [

        {
            "question":
            "How should a delayed shipment be escalated?"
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

if response.status_code == 200:

    result = response.json()

    print("Endpoint invocation successful")

    print(json.dumps(result, indent=4))

else:

    print("Endpoint invocation failed")

    print(response.text)

# COMMAND ----------

if response.status_code == 200:

    prediction = response.json()["predictions"][0]

    print("=" * 70)

    print("INTELLIGENT LOGISTICS AI ASSISTANT")

    print("=" * 70)

    print("\nQUESTION\n")

    print(prediction["question"])

    print("\nANSWER\n")

    print(prediction["answer"])

    print("\nSOURCE REFERENCES\n")

    sources = json.loads(prediction["sources"])

    for source in sources:

        print(
            f"[{source['source_id']}] "
            f"{source['document_name']}"
        )

        print("Chunk:", source["chunk_number"])

        print("Similarity:", source["similarity_score"])

        print("-" * 50)

    print("\nStatus:", prediction["status"])

    print("Total Time:", prediction["total_time"], "seconds")

# COMMAND ----------

negative_payload = {

    "dataframe_records": [

        {
            "question": "How do I prepare chocolate cake?"
        }

    ]

}

negative_response = requests.post(

    INFERENCE_URL,

    headers=w.config.authenticate(),

    json=negative_payload,

    timeout=180

)

negative_response.raise_for_status()

prediction = negative_response.json()["predictions"][0]

print("Answer:", prediction["answer"])

print("Status:", prediction["status"])

print("LLM Called:", prediction["llm_called"])

# COMMAND ----------

