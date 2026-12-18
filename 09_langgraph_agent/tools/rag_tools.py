import json

from databricks.sdk import WorkspaceClient
from langchain_core.tools import tool


RAG_ENDPOINT = "logistics-rag-endpoint"


# ============================================================
# 1. RAG ENDPOINT INVOCATION
# ============================================================

def get_policy_guidance(question: str) -> dict:

    question = question.strip()

    if not question:

        return {
            "status": "INVALID_INPUT",
            "message": "Policy question cannot be empty"
        }

    try:

        workspace = WorkspaceClient()

        response = workspace.serving_endpoints.query(
            name=RAG_ENDPOINT,
            dataframe_records=[
                {"question": question}
            ]
        )

        predictions = response.as_dict().get(
            "predictions", []
        )

        if len(predictions) != 1:

            raise ValueError(
                "Unexpected RAG endpoint response"
            )

        prediction = predictions[0]

        if isinstance(prediction, str):

            prediction = json.loads(prediction)

        sources = prediction.get("sources", [])

        if isinstance(sources, str):

            try:

                sources = json.loads(sources)

            except json.JSONDecodeError:

                sources = [sources]

        return {
            "status": prediction.get(
                "status", "UNKNOWN"
            ),

            "question": question,

            "answer": prediction.get(
                "answer", ""
            ),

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


# ============================================================
# 2. LANGGRAPH RAG TOOL
# ============================================================

@tool
def logistics_policy_tool(question: str) -> str:
    """
    Retrieve verified company logistics policy guidance
    using the retrieval-augmented generation system.

    Use this tool when the user asks about company policies,
    shipment escalation procedures, supplier responsibilities,
    delivery procedures, warehouse operations or
    transportation guidelines.

    During comprehensive shipment risk assessments,
    use this tool to retrieve policy guidance relevant
    to the identified shipment risks.

    Args:
        question: A natural language question about
                  company logistics policies.

    Returns:
        JSON containing the policy answer, retrieval status
        and supporting document sources.

    This tool does not retrieve live shipment records
    or generate machine learning predictions.

    If citation validation or retrieval fails, report that
    verified policy guidance is unavailable.
    Never invent policy answers or citations.
    """

    return json.dumps(
        get_policy_guidance(question),
        default=str
    )