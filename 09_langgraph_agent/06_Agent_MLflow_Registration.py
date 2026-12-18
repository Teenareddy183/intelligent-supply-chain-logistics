# Databricks notebook source
# MAGIC %pip install mlflow databricks-sdk databricks-langchain langgraph langchain-core databricks-sql-connector

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import json
import os
import pandas as pd

from databricks.sdk import WorkspaceClient
from databricks import sql
from databricks_langchain import ChatDatabricks
from langgraph.graph import StateGraph

workspace = WorkspaceClient()

print("MLflow version:", mlflow.__version__)
print("Deployment dependencies imported successfully")

# COMMAND ----------

spark.sql("""
CREATE SCHEMA IF NOT EXISTS logistics_catalog.agent
""")

print("Agent schema created successfully")

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")

mlflow.set_experiment(
    "/Workspace/Intelligent_Supply_Chain/Logistics_Agent_Experiment"
)

MODEL_NAME = "logistics_catalog.agent.logistics_agent"

AGENT_ENDPOINT = "logistics-agent-endpoint"

print("Registry:", mlflow.get_registry_uri())
print("Model name:", MODEL_NAME)
print("Serving endpoint:", AGENT_ENDPOINT)

# COMMAND ----------

warehouses = list(workspace.warehouses.list())

print("=" * 60)
print("AVAILABLE SQL WAREHOUSES")
print("=" * 60)

for warehouse in warehouses:

    print(
        "Name:", warehouse.name,
        "| ID:", warehouse.id,
        "| State:", warehouse.state
    )

# COMMAND ----------

print("=" * 60)
print("EXISTING SERVING ENDPOINTS")
print("=" * 60)

for endpoint in workspace.serving_endpoints.list():

    print(
        endpoint.name,
        "|",
        endpoint.state.ready
        if endpoint.state else "UNKNOWN"
    )

# COMMAND ----------

CATALOG = "logistics_catalog"
SILVER = f"{CATALOG}.silver"

WAREHOUSE_ID = "YOUR_SQL_WAREHOUSE_ID"

LLM_ENDPOINT = "YOUR_CURRENT_ORCHESTRATION_LLM_ENDPOINT"

ML_ENDPOINT = "shipment-delay-endpoint"
RAG_ENDPOINT = "logistics-rag-endpoint"

MODEL_NAME = "logistics_catalog.agent.logistics_agent"
AGENT_ENDPOINT = "logistics-agent-endpoint"

print("Deployment configuration completed")

# COMMAND ----------

from databricks import sql
from databricks.sdk import WorkspaceClient

workspace = WorkspaceClient()

def get_sql_connection():

    return sql.connect(
        server_hostname=workspace.config.host.replace(
            "https://", ""
        ).rstrip("/"),
        http_path=f"/sql/1.0/warehouses/{WAREHOUSE_ID}",
        credentials_provider=lambda: workspace.config.authenticate
    )

print("SQL connection function created")

# COMMAND ----------

def execute_sql(query, parameters=None):

    with get_sql_connection() as connection:

        with connection.cursor() as cursor:

            if parameters is None:
                cursor.execute(query)
            else:
                cursor.execute(query, parameters)

            rows = cursor.fetchall()

            return [row.asDict() for row in rows]

print("SQL execution function created")

# COMMAND ----------

WAREHOUSE_ID = warehouses[0].id

results = execute_sql(f"""
    SELECT
        shipment_status,
        COUNT(*) AS total_shipments
    FROM {SILVER}.shipments
    GROUP BY shipment_status
    ORDER BY total_shipments DESC
""")

print("=" * 60)
print("SQL CONNECTIVITY VALIDATION")
print("=" * 60)

display(pd.DataFrame(results))

print("SQL connectivity successful")

# COMMAND ----------

required_tables = [
    "shipments",
    "orders",
    "order_items",
    "suppliers",
    "carriers",
    "vehicles",
    "warehouses",
    "vehicle_events"
]

for table in required_tables:

    try:

        result = execute_sql(f"""
            SELECT COUNT(*) AS total_records
            FROM {SILVER}.{table}
        """)

        print(
            f"{table:20} | PASS | "
            f"Records: {result[0]['total_records']}"
        )

    except Exception as e:

        print(f"{table:20} | FAIL | {str(e)}")

# COMMAND ----------

import sys
import json
import importlib.util

PROJECT_PATH = (
    "/Workspace/Intelligent_Supply_Chain/LangGraph_Agent"
)

if PROJECT_PATH not in sys.path:
    sys.path.insert(0, PROJECT_PATH)

sql_tools_spec = importlib.util.spec_from_file_location(
    "tools.sql_tools",
    f"{PROJECT_PATH}/tools/sql_tools.py"
)
sql_tools_module = importlib.util.module_from_spec(sql_tools_spec)
sys.modules["tools.sql_tools"] = sql_tools_module
sql_tools_spec.loader.exec_module(sql_tools_module)

sql_tools = sql_tools_module.sql_tools
shipment_details_tool = sql_tools_module.shipment_details_tool
shipment_tracking_tool = sql_tools_module.shipment_tracking_tool
active_shipments_tool = sql_tools_module.active_shipments_tool
shipment_status_summary_tool = sql_tools_module.shipment_status_summary_tool

print("Deployment SQL tools imported successfully")

for selected_tool in sql_tools:
    print(selected_tool.name)

# COMMAND ----------

test_cases = [
    (
        shipment_details_tool,
        {"shipment_id": "SHP01969"}
    ),
    (
        shipment_tracking_tool,
        {"shipment_id": "SHP01969", "limit": 5}
    ),
    (
        active_shipments_tool,
        {"limit": 5}
    ),
    (
        shipment_status_summary_tool,
        {}
    )
]

print("=" * 60)
print("DEPLOYMENT SQL TOOL VALIDATION")
print("=" * 60)

passed = 0

for selected_tool, arguments in test_cases:

    result = json.loads(
        selected_tool.invoke(arguments)
    )

    status = result.get("status")

    print(f"{selected_tool.name:35} | {status}")

    if status == "SUCCESS":
        passed += 1
    else:
        print(result)

print("=" * 60)
print("Passed:", passed, "/", len(test_cases))
print("Pass rate:", passed / len(test_cases) * 100, "%")

# COMMAND ----------

import importlib.util
import sys

ml_tools_spec = importlib.util.spec_from_file_location(
    "tools.ml_tools",
    "/Workspace/Intelligent_Supply_Chain/LangGraph_Agent/tools/ml_tools.py"
)
ml_tools_module = importlib.util.module_from_spec(ml_tools_spec)
sys.modules["tools.ml_tools"] = ml_tools_module
ml_tools_spec.loader.exec_module(ml_tools_module)

prepare_shipment_features = ml_tools_module.prepare_shipment_features
predict_shipment_delay = ml_tools_module.predict_shipment_delay
shipment_delay_tool = ml_tools_module.shipment_delay_tool

model_metadata, _ = ml_tools_module.load_model_config()
FEATURE_COLUMNS = model_metadata["feature_columns"]
NUMERICAL_FEATURES = model_metadata["numerical_features"]
CATEGORICAL_FEATURES = model_metadata["categorical_features"]

print("ML deployment module imported successfully")

print("Numerical features:", len(NUMERICAL_FEATURES))
print("Categorical features:", len(CATEGORICAL_FEATURES))
print("Total features:", len(FEATURE_COLUMNS))

# COMMAND ----------

features = prepare_shipment_features("SHP01969")

print("=" * 60)
print("ML FEATURE PREPARATION VALIDATION")
print("=" * 60)

print("Expected features:", len(FEATURE_COLUMNS))
print("Prepared features:", len(features))

assert list(features.keys()) == FEATURE_COLUMNS

print("Feature names and order: PASS")

display(pd.DataFrame([features]))

# COMMAND ----------

ml_result = json.loads(
    shipment_delay_tool.invoke({
        "shipment_id": "SHP01969"
    })
)

print("=" * 60)
print("DEPLOYMENT ML TOOL VALIDATION")
print("=" * 60)

print(json.dumps(ml_result, indent=4))

print(
    "\nEvaluation:",
    "PASS" if ml_result["status"] == "SUCCESS"
    else "FAIL"
)

# COMMAND ----------

import json

from deployment.rag_tools import logistics_policy_tool

rag_result = json.loads(
    logistics_policy_tool.invoke({
        "question":
            "What is the procedure for escalating a delayed shipment?"
    })
)

print("=" * 60)
print("DEPLOYMENT RAG TOOL VALIDATION")
print("=" * 60)

print(json.dumps(rag_result, indent=4))

print(
    "\nEvaluation:",
    "PASS" if rag_result["status"] == "SUCCESS"
    else "FAIL"
)

# COMMAND ----------

from deployment.agent import (
    logistics_agent,
    agent_tools,
    invoke_agent
)

print("=" * 60)
print("DEPLOYMENT AGENT CONFIGURATION")
print("=" * 60)

print("Total tools:", len(agent_tools))

for selected_tool in agent_tools:
    print(selected_tool.name)

print("\nAgent compiled successfully")

# COMMAND ----------

import json

from langchain_core.messages import ToolMessage
from IPython.display import Markdown, display

deployment_result = invoke_agent(
    """
    Generate a comprehensive shipment risk report
    for SHP01969.

    Include shipment details, tracking events,
    ML delay prediction, policy guidance,
    overdue status and recommended actions.
    """
)

tool_statuses = {}

for message in deployment_result["messages"]:

    if isinstance(message, ToolMessage):

        try:
            output = json.loads(message.content)

            tool_statuses[message.name] = output.get(
                "status", "UNKNOWN"
            )

        except (ValueError, TypeError, AttributeError):

            tool_statuses[message.name] = "INVALID_RESPONSE"

required_tools = [
    "shipment_details_tool",
    "shipment_tracking_tool",
    "shipment_delay_tool",
    "logistics_policy_tool"
]

print("=" * 60)
print("DEPLOYMENT AGENT VALIDATION")
print("=" * 60)

for name in required_tools:

    print(
        name,
        "|",
        tool_statuses.get(name, "NOT_EXECUTED")
    )

coverage = sum(
    name in tool_statuses
    for name in required_tools
) / len(required_tools) * 100

success_rate = sum(
    tool_statuses.get(name) == "SUCCESS"
    for name in required_tools
) / len(required_tools) * 100

print("\nTool coverage:", coverage, "%")
print("Response success rate:", success_rate, "%")

display(
    Markdown(
        deployment_result["messages"][-1].content
    )
)

# COMMAND ----------

import mlflow
import pandas as pd
import json

from mlflow.pyfunc import PythonModel


class LogisticsAgentModel(PythonModel):

    def load_context(self, context):

        from deployment.agent import invoke_agent

        self.invoke_agent = invoke_agent

    def predict(self, context, model_input, params=None):

        from langchain_core.messages import ToolMessage

        responses = []

        for question in model_input["question"]:

            try:

                result = self.invoke_agent(str(question))

                tool_statuses = {}

                for message in result["messages"]:

                    if isinstance(message, ToolMessage):

                        output = json.loads(message.content)

                        tool_statuses[message.name] = (
                            output.get("status", "UNKNOWN")
                        )

                answer = result["messages"][-1].content

                if not isinstance(answer, str):
                    answer = json.dumps(answer, default=str)

                responses.append({
                    "question": str(question),
                    "answer": answer,
                    "executed_tools": json.dumps(
                        list(tool_statuses.keys())
                    ),
                    "tool_statuses": json.dumps(tool_statuses),
                    "status": (
                        "SUCCESS"
                        if tool_statuses and all(
                            value == "SUCCESS"
                            for value in tool_statuses.values()
                        )
                        else "REVIEW_REQUIRED"
                    )
                })

            except Exception as e:

                responses.append({
                    "question": str(question),
                    "answer": "Agent execution failed.",
                    "executed_tools": "[]",
                    "tool_statuses": "{}",
                    "status": "ERROR"
                })

        return pd.DataFrame(responses)

# COMMAND ----------

from mlflow.models import ModelSignature
from mlflow.types import Schema, ColSpec

input_schema = Schema([
    ColSpec("string", "question")
])

output_schema = Schema([
    ColSpec("string", "question"),
    ColSpec("string", "answer"),
    ColSpec("string", "executed_tools"),
    ColSpec("string", "tool_statuses"),
    ColSpec("string", "status")
])

signature = ModelSignature(
    inputs=input_schema,
    outputs=output_schema
)

print("Model signature configured successfully")

# COMMAND ----------

from importlib.metadata import version

packages = [
    "mlflow",
    "pandas",
    "databricks-sdk",
    "databricks-sql-connector",
    "databricks-langchain",
    "langchain-core",
    "langgraph",
    "cloudpickle"
]

pip_requirements = [
    f"{package}=={version(package)}"
    for package in packages
]

for requirement in pip_requirements:
    print(requirement)

# COMMAND ----------

from mlflow.models.resources import (
    DatabricksServingEndpoint,
    DatabricksSQLWarehouse,
    DatabricksTable
)

WAREHOUSE_ID = "f7095e7b178bed57"
LLM_ENDPOINT = "databricks-llama-4-maverick"
ML_ENDPOINT = "shipment-delay-endpoint"
RAG_ENDPOINT = "logistics-rag-endpoint"

resources = [
    DatabricksSQLWarehouse(
        warehouse_id=WAREHOUSE_ID
    ),
    DatabricksServingEndpoint(
        endpoint_name=LLM_ENDPOINT
    ),
    DatabricksServingEndpoint(
        endpoint_name=ML_ENDPOINT
    ),
    DatabricksServingEndpoint(
        endpoint_name=RAG_ENDPOINT
    )
]

required_tables = [
    "shipments",
    "orders",
    "order_items",
    "suppliers",
    "carriers",
    "vehicles",
    "warehouses",
    "vehicle_events"
]

resources.extend([
    DatabricksTable(
        table_name=f"logistics_catalog.silver.{table}"
    )
    for table in required_tables
])

print("Resource dependencies:", len(resources))

# COMMAND ----------

import os

PROJECT_PATH = (
    "/Workspace/Intelligent_Supply_Chain/LangGraph_Agent"
)

DEPLOYMENT_PATH = os.path.join(
    PROJECT_PATH,
    "deployment"
)

assert os.path.isdir(DEPLOYMENT_PATH), (
    "Deployment folder not found"
)

mlflow.set_registry_uri("databricks-uc")

with mlflow.start_run(
    run_name="Logistics_LangGraph_Agent"
) as run:

    mlflow.log_params({
        "agent_framework": "LangGraph",
        "total_tools": 6,
        "sql_tools": 4,
        "ml_tools": 1,
        "rag_tools": 1,
        "orchestration": "Autonomous",
        "llm_endpoint": LLM_ENDPOINT,
        "ml_endpoint": ML_ENDPOINT,
        "rag_endpoint": RAG_ENDPOINT
    })

    model_info = mlflow.pyfunc.log_model(
        artifact_path="logistics_agent",
        python_model=LogisticsAgentModel(),
        code_paths=[DEPLOYMENT_PATH],
        pip_requirements=pip_requirements,
        signature=signature,
        resources=resources
    )

    RUN_ID = run.info.run_id

print("=" * 60)
print("AGENT MODEL LOGGED SUCCESSFULLY")
print("=" * 60)

print("Run ID:", RUN_ID)
print("Model URI:", model_info.model_uri)

# COMMAND ----------

loaded_model = mlflow.pyfunc.load_model(
    model_info.model_uri
)

test_input = pd.DataFrame([
    {
        "question":
            "Get shipment details for SHP01969"
    }
])

prediction = loaded_model.predict(test_input)

display(prediction)

assert prediction.iloc[0]["status"] == "SUCCESS", (
    "Logged model validation failed"
)

print("MLflow model validation successful")

# COMMAND ----------

MODEL_NAME = "logistics_catalog.agent.logistics_agent"

registered_model = mlflow.register_model(
    model_uri=model_info.model_uri,
    name=MODEL_NAME
)

MODEL_VERSION = str(registered_model.version)

print("=" * 60)
print("AGENT REGISTRATION SUCCESSFUL")
print("=" * 60)

print("Registered model:", MODEL_NAME)
print("Model version:", MODEL_VERSION)
print("Status:", registered_model.status)

# COMMAND ----------

from mlflow.tracking import MlflowClient

client = MlflowClient()

model_version = client.get_model_version(
    name=MODEL_NAME,
    version=MODEL_VERSION
)

print("Model name:", model_version.name)
print("Version:", model_version.version)
print("Status:", model_version.status)

# COMMAND ----------

