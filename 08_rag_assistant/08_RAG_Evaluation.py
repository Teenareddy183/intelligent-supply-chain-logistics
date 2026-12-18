# Databricks notebook source
# MAGIC %pip install faiss-cpu
import json
import pandas as pd

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_RAG_Core

# COMMAND ----------

print("RAG evaluation environment ready")

print("Embedding Model:", EMBEDDING_MODEL)

print("LLM Model:", LLM_MODEL)

print("FAISS Vectors:", faiss_index.ntotal)

print("Similarity Threshold:", SIMILARITY_THRESHOLD)

# COMMAND ----------

evaluation_data = [

    {
        "category": "Supplier",
        "question": "What are the responsibilities of suppliers?",
        "expected_document": "supplier_agreement.txt"
    },

    {
        "category": "Supplier",
        "question": "How should suppliers communicate potential supply disruptions?",
        "expected_document": "supplier_agreement.txt"
    },

    {
        "category": "Delivery",
        "question": "What happens when a delivery attempt fails?",
        "expected_document": "delivery_policy.txt"
    },

    {
        "category": "Delivery",
        "question": "How should customers be informed about delivery delays?",
        "expected_document": "delivery_policy.txt"
    },

    {
        "category": "Warehouse",
        "question": "How should damaged inventory be handled?",
        "expected_document": "warehouse_sop.txt"
    },

    {
        "category": "Warehouse",
        "question": "How is opening and closing stock reconciled?",
        "expected_document": "warehouse_sop.txt"
    },

    {
        "category": "Escalation",
        "question": "How should delayed shipments be escalated?",
        "expected_document": "shipment_escalation_procedure.txt"
    },

    {
        "category": "Escalation",
        "question": "When should a shipment incident be acknowledged?",
        "expected_document": "shipment_escalation_procedure.txt"
    },

    {
        "category": "Transportation",
        "question": "What are the responsibilities of vehicle drivers?",
        "expected_document": "transportation_guidelines.txt"
    },

    {
        "category": "Transportation",
        "question": "What transportation records should carriers maintain?",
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
    },

    {
        "category": "Out of Scope",
        "question": "Who invented the telephone?",
        "expected_document": None
    },

    {
        "category": "Out of Scope",
        "question": "Explain quantum computing.",
        "expected_document": None
    },

    {
        "category": "Out of Scope",
        "question": "How do I learn Python programming?",
        "expected_document": None
    }
]

print("Total evaluation questions:", len(evaluation_data))

# COMMAND ----------

from datetime import datetime, timezone
import uuid

evaluation_results = []

evaluation_run_id = str(uuid.uuid4())

for i, test in enumerate(evaluation_data, start=1):

    print(f"Evaluating {i}/{len(evaluation_data)}")

    try:

        response = logistics_rag(test["question"])

        expected = test["expected_document"]

        cited_documents = [
            source["document_name"]
            for source in response["sources"]
        ]

        is_out_of_scope = expected is None

        if is_out_of_scope:

            passed = response["status"] in [
                "NO_RELEVANT_CONTEXT",
                "INSUFFICIENT_INFORMATION"
            ]

        else:

            passed = (
                response["status"] == "SUCCESS"
                and expected in cited_documents
            )

        evaluation_results.append({

            "run_id": evaluation_run_id,

            "category": test["category"],

            "question": test["question"],

            "expected_document": expected,

            "generated_answer": response["answer"],

            "cited_documents": ", ".join(cited_documents),

            "source_evidence": json.dumps(
                response["sources"],
                ensure_ascii=False
            ),

            "total_citations": len(response["sources"]),

            "retrieved_chunks": response["retrieved_chunks"],

            "response_status": response["status"],

            "llm_called": response["llm_called"],

            "retrieval_time": response["retrieval_time"],

            "generation_time": response["generation_time"],

            "total_time": response["total_time"],

            "test_result": "PASS" if passed else "REVIEW",

            "evaluation_timestamp": datetime.now(timezone.utc)

        })

    except Exception as error:

        print("Error:", str(error))

        evaluation_results.append({

            "run_id": evaluation_run_id,

            "category": test["category"],

            "question": test["question"],

            "expected_document": test["expected_document"],

            "generated_answer": str(error),

            "cited_documents": "",

            "source_evidence": "[]",

            "total_citations": 0,

            "retrieved_chunks": 0,

            "response_status": "ERROR",

            "llm_called": None,

            "retrieval_time": None,

            "generation_time": None,

            "total_time": None,

            "test_result": "ERROR",

            "evaluation_timestamp": datetime.now(timezone.utc)

        })

print("Evaluation completed successfully")

# COMMAND ----------

evaluation_pdf = pd.DataFrame(evaluation_results)

display(
    evaluation_pdf[
        [
            "category",
            "question",
            "expected_document",
            "cited_documents",
            "total_citations",
            "response_status",
            "total_time",
            "test_result"
        ]
    ]
)

# COMMAND ----------

in_scope = evaluation_pdf[
    evaluation_pdf["category"] != "Out of Scope"
]

out_scope = evaluation_pdf[
    evaluation_pdf["category"] == "Out of Scope"
]

successful_answers = in_scope[
    in_scope["response_status"] == "SUCCESS"
]

overall_pass_rate = (
    evaluation_pdf["test_result"] == "PASS"
).mean() * 100

source_coverage = (
    in_scope["test_result"] == "PASS"
).mean() * 100

generation_success = (
    in_scope["response_status"] == "SUCCESS"
).mean() * 100

rejection_accuracy = (
    out_scope["test_result"] == "PASS"
).mean() * 100

citation_presence = (
    (in_scope["total_citations"] > 0).mean() * 100
)

average_retrieval = evaluation_pdf[
    "retrieval_time"
].mean()

average_generation = successful_answers[
    "generation_time"
].mean()

average_response = successful_answers[
    "total_time"
].mean()

print("=" * 65)

print("RAG EVALUATION METRICS")

print("=" * 65)

print("Total Questions:", len(evaluation_pdf))

print("In-Scope Questions:", len(in_scope))

print("Out-of-Scope Questions:", len(out_scope))

print("Overall Test Pass Rate:",
      round(overall_pass_rate, 2), "%")

print("Expected Source Coverage:",
      round(source_coverage, 2), "%")

print("Answer Generation Success:",
      round(generation_success, 2), "%")

print("Citation Presence Rate:",
      round(citation_presence, 2), "%")

print("Out-of-Scope Rejection Accuracy:",
      round(rejection_accuracy, 2), "%")

print("Average Retrieval Time:",
      round(average_retrieval, 3), "seconds")

print("Average Generation Time:",
      round(average_generation, 3), "seconds")

print("Average Successful Response Time:",
      round(average_response, 3), "seconds")

print("=" * 65)

# COMMAND ----------

review_questions = evaluation_pdf[
    evaluation_pdf["test_result"] != "PASS"
]

print("Questions requiring review:", len(review_questions))

if not review_questions.empty:

    display(
        review_questions[
            [
                "question",
                "expected_document",
                "cited_documents",
                "generated_answer",
                "response_status"
            ]
        ]
    )

else:

    print("All evaluation tests passed")

# COMMAND ----------

evaluation_df = spark.createDataFrame(
    evaluation_results
)

evaluation_df.write \
    .format("delta") \
    .mode("append") \
    .saveAsTable(
        "logistics_catalog.rag.rag_evaluation_results"
    )

print("Evaluation results stored successfully")

print("Evaluation Run ID:", evaluation_run_id)

# COMMAND ----------

metrics_data = [{

    "run_id": evaluation_run_id,

    "embedding_model": EMBEDDING_MODEL,

    "llm_model": LLM_MODEL,

    "vector_database": "FAISS",

    "index_type": "IndexFlatIP",

    "similarity_threshold": float(SIMILARITY_THRESHOLD),

    "total_questions": int(len(evaluation_pdf)),

    "overall_pass_rate": float(overall_pass_rate),

    "expected_source_coverage": float(source_coverage),

    "generation_success_rate": float(generation_success),

    "citation_presence_rate": float(citation_presence),

    "rejection_accuracy": float(rejection_accuracy),

    "average_retrieval_time": float(average_retrieval),

    "average_generation_time": float(average_generation),

    "average_response_time": float(average_response),

    "evaluation_timestamp": datetime.now(timezone.utc)

}]

metrics_df = spark.createDataFrame(metrics_data)

metrics_df.write \
    .format("delta") \
    .mode("append") \
    .saveAsTable(
        "logistics_catalog.rag.rag_evaluation_metrics"
    )

display(metrics_df)

# COMMAND ----------

for record in evaluation_results:

    if record["response_status"] == "SUCCESS":

        print("=" * 80)

        print("QUESTION:")
        print(record["question"])

        print("\nGENERATED ANSWER:")
        print(record["generated_answer"])

        print("\nSUPPORTING EVIDENCE:")

        sources = json.loads(record["source_evidence"])

        for source in sources:

            print(
                "\n",
                source["source_id"],
                source["document_name"],
                "Chunk:",
                source["chunk_number"]
            )

            print(source["evidence"])

        print("-" * 80)

# COMMAND ----------

