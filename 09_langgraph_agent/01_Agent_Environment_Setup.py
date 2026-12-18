# Databricks notebook source
# MAGIC %pip install langgraph langchain-core langchain-openai databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------


import os
import json
import pandas as pd
import numpy as np

from typing import TypedDict, Annotated, Literal

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.graph.message import add_messages

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage
)

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from databricks.sdk import WorkspaceClient

print("All agent libraries imported successfully")

# COMMAND ----------

from importlib.metadata import version

libraries = [

    "langgraph",
    "langchain-core",
    "langchain-openai",
    "databricks-sdk"
]

for library in libraries:

    print(f"{library}: {version(library)}")

# COMMAND ----------

CATALOG = "logistics_catalog"

SILVER_SCHEMA = f"{CATALOG}.silver"
GOLD_SCHEMA = f"{CATALOG}.gold"
ML_SCHEMA = f"{CATALOG}.ml"

ML_ENDPOINT = "shipment-delay-endpoint"

RAG_ENDPOINT = "logistics-rag-endpoint"

MODEL_PATH = (
    "/Volumes/logistics_catalog/ml/model_artifacts/"
)

workspace = WorkspaceClient()

DATABRICKS_HOST = workspace.config.host.rstrip("/")

ML_ENDPOINT_URL = (
    f"{DATABRICKS_HOST}/serving-endpoints/"
    f"{ML_ENDPOINT}/invocations"
)

RAG_ENDPOINT_URL = (
    f"{DATABRICKS_HOST}/serving-endpoints/"
    f"{RAG_ENDPOINT}/invocations"
)

print("Catalog:", CATALOG)
print("ML endpoint:", ML_ENDPOINT_URL)
print("RAG endpoint:", RAG_ENDPOINT_URL)
print("Project configuration successful")

# COMMAND ----------

endpoint_results = []

for endpoint_name in [ML_ENDPOINT, RAG_ENDPOINT]:

    try:

        endpoint = workspace.serving_endpoints.get(
            name=endpoint_name
        )

        ready = getattr(
            endpoint.state.ready,
            "value",
            str(endpoint.state.ready)
        )

        config_status = getattr(
            endpoint.state.config_update,
            "value",
            str(endpoint.state.config_update)
        )

        endpoint_results.append({

            "endpoint_name": endpoint_name,
            "ready_status": ready,
            "configuration_status": config_status
        })

    except Exception as error:

        endpoint_results.append({

            "endpoint_name": endpoint_name,
            "ready_status": "ERROR",
            "configuration_status": str(error)
        })

endpoint_status_df = pd.DataFrame(
    endpoint_results
)

display(endpoint_status_df)

# COMMAND ----------

required_tables = [

    "shipments",
    "orders",
    "order_items",
    "suppliers",
    "carriers",
    "vehicles",
    "warehouses"
]

table_results = []

for table_name in required_tables:

    full_name = f"{SILVER_SCHEMA}.{table_name}"

    try:

        count = spark.table(full_name).count()

        table_results.append({

            "table_name": full_name,
            "records": count,
            "status": "PASS"
        })

    except Exception as error:

        table_results.append({

            "table_name": full_name,
            "records": None,
            "status": str(error)
        })

display(pd.DataFrame(table_results))

# COMMAND ----------

with open(
    os.path.join(
        MODEL_PATH,
        "model_metadata.json"
    )
) as file:

    model_metadata = json.load(file)

feature_columns = model_metadata[
    "feature_columns"
]

numerical_features = model_metadata[
    "numerical_features"
]

categorical_features = model_metadata[
    "categorical_features"
]

print("Total input features:", len(feature_columns))
print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))

display(

    pd.DataFrame({

        "feature_name": feature_columns,

        "feature_type": [

            "Numerical"
            if feature in numerical_features
            else "Categorical"

            for feature in feature_columns
        ]
    })
)

# COMMAND ----------

with open(
    os.path.join(
        MODEL_PATH,
        "risk_configuration.json"
    )
) as file:

    risk_config = json.load(file)

print(
    json.dumps(
        risk_config,
        indent=4
    )
)

# COMMAND ----------

print("=" * 60)
print("LANGGRAPH AGENT ENVIRONMENT VERIFICATION")
print("=" * 60)

print("LangGraph imports: SUCCESS")

print("Databricks SDK: INITIALIZED")

print(
    "ML endpoint ready:",
    (
        endpoint_status_df.loc[
            endpoint_status_df["endpoint_name"] == ML_ENDPOINT,
            "ready_status"
        ] == "READY"
    ).any()
)

print(
    "RAG endpoint ready:",
    (
        endpoint_status_df.loc[
            endpoint_status_df["endpoint_name"] == RAG_ENDPOINT,
            "ready_status"
        ] == "READY"
    ).any()
)

print(
    "Silver tables accessible:",
    sum(
        result["status"] == "PASS"
        for result in table_results
    ),
    "/ 7"
)

print("ML input features:", len(feature_columns))

print("Risk configuration: LOADED")

print("LLM connection: PENDING VERIFICATION")

print("=" * 60)

# COMMAND ----------

