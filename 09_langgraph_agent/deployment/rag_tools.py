import json

from databricks.sdk import WorkspaceClient
from langchain_core.tools import tool

RAG_ENDPOINT = "logistics-rag-endpoint"


def get_policy_guidance(question):

    question = question.strip()

    if not question:
        return {
            "status": "INVALID_INPUT",
            "message": "Question cannot be empty"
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
            raise ValueError("Invalid RAG response")

        prediction = predictions[0]

        if isinstance(prediction, str):
            prediction = json.loads(prediction)

        sources = prediction.get("sources", [])

        if isinstance(sources, str):
            sources = json.loads(sources)

        status = prediction.get("status", "UNKNOWN")

        if status == "SUCCESS" and not sources:
            status = "INVALID_CITATIONS"

        return {
            "status": status,
            "question": question,

            "answer": (
                prediction.get("answer")
                if status == "SUCCESS"
                else None
            ),

            "sources": (
                sources if status == "SUCCESS" else []
            ),

            "retrieved_chunks":
                prediction.get("retrieved_chunks"),

            "llm_called":
                prediction.get("llm_called"),

            "retrieval_time":
                prediction.get("retrieval_time"),

            "generation_time":
                prediction.get("generation_time"),

            "total_time":
                prediction.get("total_time"),

            "model_endpoint": RAG_ENDPOINT
        }

    except Exception as e:

        return {
            "status": "ERROR",
            "question": question,
            "message": str(e)
        }


@tool
def logistics_policy_tool(question: str) -> str:
    """
    Retrieve company policy guidance with verified sources.

    Use this tool for delivery policies, shipment escalation,
    supplier responsibilities, transportation guidelines
    and warehouse operating procedures.

    Use it during comprehensive shipment risk assessments
    to identify policy-grounded recommended actions.

    Only use policy answers with SUCCESS status.
    Never invent policy requirements or citations.
    """

    return json.dumps(
        get_policy_guidance(question),
        default=str
    )