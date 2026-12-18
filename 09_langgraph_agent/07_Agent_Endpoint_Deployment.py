# Databricks notebook source
import json
import time
import mlflow

from databricks.sdk import WorkspaceClient
from mlflow.tracking import MlflowClient

workspace = WorkspaceClient()

mlflow.set_registry_uri("databricks-uc")

client = MlflowClient()

print("Deployment environment initialized")

# COMMAND ----------

MODEL_NAME = "logistics_catalog.agent.logistics_agent"

AGENT_ENDPOINT = "logistics-agent-endpoint"

versions = client.search_model_versions(
    f"name = '{MODEL_NAME}'"
)

ready_versions = [
    v for v in versions
    if v.status == "READY"
]

if not ready_versions:
    raise ValueError("No ready agent model versions found")

latest_version = max(
    ready_versions,
    key=lambda v: int(v.version)
)

MODEL_VERSION = str(latest_version.version)

print("=" * 60)
print("AGENT DEPLOYMENT CONFIGURATION")
print("=" * 60)

print("Model:", MODEL_NAME)
print("Version:", MODEL_VERSION)
print("Endpoint:", AGENT_ENDPOINT)
print("Model status:", latest_version.status)

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    ServedEntityInput
)

workspace = WorkspaceClient()

print("Endpoint:", AGENT_ENDPOINT)
print("Model:", MODEL_NAME)
print("Version:", MODEL_VERSION)

deployment = workspace.serving_endpoints.create(
    name=AGENT_ENDPOINT,
    config=EndpointCoreConfigInput(
        name=AGENT_ENDPOINT,
        served_entities=[
            ServedEntityInput(
                entity_name=MODEL_NAME,
                entity_version=str(MODEL_VERSION),
                workload_size="Small",
                scale_to_zero_enabled=True
            )
        ]
    )
)

print("Endpoint creation requested successfully")

# COMMAND ----------

import time

MAX_CHECKS = 60
WAIT_SECONDS = 30

for attempt in range(MAX_CHECKS):

    endpoint = workspace.serving_endpoints.get(
        name=AGENT_ENDPOINT
    )

    ready_status = endpoint.state.ready.value
    config_status = endpoint.state.config_update.value

    print(
        f"Check {attempt + 1} | "
        f"Ready: {ready_status} | "
        f"Config: {config_status}"
    )

    if (
        ready_status == "READY"
        and config_status == "NOT_UPDATING"
    ):
        print("\nAGENT ENDPOINT DEPLOYED SUCCESSFULLY")
        break

    if config_status == "UPDATE_FAILED":
        print("\nENDPOINT DEPLOYMENT FAILED")
        print(endpoint.state)
        break

    time.sleep(WAIT_SECONDS)

else:
    print("Deployment has not completed within 30 minutes.")
    print("Check the Databricks Serving UI.")

# COMMAND ----------

