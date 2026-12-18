# Databricks notebook source
# MAGIC %pip install langchain-core databricks-sdk

# COMMAND ----------

import json
from databricks.sdk import WorkspaceClient

workspace = WorkspaceClient()

RAG_ENDPOINT = "logistics-rag-endpoint"

endpoint = workspace.serving_endpoints.get(
    name=RAG_ENDPOINT
)

print("Endpoint:", RAG_ENDPOINT)
print("Endpoint state:", endpoint.state.ready)

# Test endpoint invocation

response = workspace.serving_endpoints.query(
    name=RAG_ENDPOINT,
    dataframe_records=[
        {
            "question": "How should a delayed shipment be escalated?"
        }
    ]
)

print(
    json.dumps(
        response.as_dict(),
        indent=4,
        default=str
    )
)

# COMMAND ----------

import json
from databricks.sdk import WorkspaceClient
from langchain_core.tools import tool

workspace = WorkspaceClient()

RAG_ENDPOINT = "logistics-rag-endpoint"


def get_policy_guidance(question: str) -> dict:

    question = question.strip()

    if not question:
        return {
            "status": "INVALID_INPUT",
            "message": "Policy question cannot be empty"
        }

    try:

        # Invoke existing RAG endpoint
        response = workspace.serving_endpoints.query(
            name=RAG_ENDPOINT,
            dataframe_records=[
                {"question": question}
            ]
        )

        response_data = response.as_dict()

        predictions = response_data.get(
            "predictions", []
        )

        if len(predictions) != 1:
            raise ValueError(
                "Unexpected RAG endpoint response"
            )

        prediction = predictions[0]

        if isinstance(prediction, str):
            prediction = json.loads(prediction)

        # Extract supporting sources
        sources = prediction.get("sources", [])

        if isinstance(sources, str):
            try:
                sources = json.loads(sources)
            except json.JSONDecodeError:
                sources = [sources]

        # Return policy-grounded response
        return {
            "status": prediction.get(
                "status", "UNKNOWN"
            ),

            "question": question,

            "answer": prediction.get("answer", ""),

            "sources": sources,

            "retrieved_chunks": prediction.get(
                "retrieved_chunks"
            ),

            "llm_called": prediction.get(
                "llm_called"
            ),

            "retrieval_time": prediction.get(
                "retrieval_time"
            ),

            "generation_time": prediction.get(
                "generation_time"
            ),

            "total_time": prediction.get(
                "total_time"
            ),

            "model_endpoint": RAG_ENDPOINT
        }

    except Exception as error:

        return {
            "status": "ERROR",
            "question": question,
            "message": str(error)
        }


@tool
def logistics_policy_tool(question: str) -> str:
    """
    Retrieve company policy guidance for logistics
    operations, shipment delays, escalation procedures,
    supplier responsibilities, transportation guidelines
    and warehouse operations.

    Returns policy-grounded answers with supporting sources.
    Use this tool instead of inventing company policies.
    """

    result = get_policy_guidance(question)

    return json.dumps(result, default=str)


print("RAG policy function created successfully")
print("LangGraph RAG tool created successfully")
print("Tool name:", logistics_policy_tool.name)

# COMMAND ----------

import json

result = logistics_policy_tool.invoke({
    "question": "What actions should be taken when a shipment is delayed?"
})

print(
    json.dumps(
        json.loads(result),
        indent=4,
        default=str
    )
)

# COMMAND ----------

import json
import pandas as pd

test_cases = [
    {
        "test": "Delivery policy",
        "question": "What happens when a delivery attempt fails?",
        "expected": "SUCCESS"
    },
    {
        "test": "Shipment escalation",
        "question": "How should a delayed shipment be escalated?",
        "expected": "SUCCESS"
    },
    {
        "test": "Supplier agreement",
        "question": "What are the responsibilities of suppliers?",
        "expected": "SUCCESS"
    },
    {
        "test": "Transportation guidelines",
        "question": "What vehicle safety checks are required before dispatch?",
        "expected": "SUCCESS"
    },
    {
        "test": "Warehouse SOP",
        "question": "How should damaged inventory be handled?",
        "expected": "SUCCESS"
    },
    {
        "test": "Out of scope",
        "question": "What is the capital of Japan?",
        "expected": "INSUFFICIENT_INFORMATION"
    },
    {
        "test": "Empty question",
        "question": "",
        "expected": "INVALID_INPUT"
    }
]

test_results = []

for case in test_cases:

    response = json.loads(
        logistics_policy_tool.invoke({
            "question": case["question"]
        })
    )

    actual = response.get("status")

    # Corrected validation logic
    if case["test"] == "Out of scope":
        passed = actual in [
            "INSUFFICIENT_INFORMATION",
            "NO_RELEVANT_CONTEXT"
        ]
    else:
        passed = actual == case["expected"]

    if case["expected"] == "SUCCESS":
        passed = (
            passed
            and bool(response.get("answer"))
            and bool(response.get("sources"))
        )

    test_results.append({
        "test_case": case["test"],
        "expected_status": case["expected"],
        "actual_status": actual,
        "sources_available": bool(
            response.get("sources")
        ),
        "validation": "PASS" if passed else "REVIEW"
    })

display(pd.DataFrame(test_results))

print(
    "Tests passed:",
    sum(
        r["validation"] == "PASS"
        for r in test_results
    ),
    "/",
    len(test_results)
)