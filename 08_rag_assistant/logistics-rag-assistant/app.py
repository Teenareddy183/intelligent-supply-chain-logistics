import json
import os
import time

import requests
import streamlit as st
from databricks.sdk import WorkspaceClient

st.set_page_config(page_title="Logistics | Policy desk", page_icon="📦")
endpoint = os.getenv("RAG_ENDPOINT", "logistics-rag-endpoint")


def ask(question):
    w = WorkspaceClient()
    start = time.perf_counter()
    response = requests.post(
        f"{w.config.host.rstrip('/')}/serving-endpoints/{endpoint}/invocations",
        headers=w.config.authenticate(),
        json={"dataframe_records": [{"question": question}]},
        timeout=(10, 180),
    )
    response.raise_for_status()
    row = response.json()["predictions"][0]
    sources = row.get("sources") or []
    if isinstance(sources, str):
        sources = json.loads(sources)
    if not isinstance(sources, list) or not isinstance(row["answer"], str):
        raise ValueError("Unexpected prediction")
    return dict(row, sources=sources, elapsed=time.perf_counter() - start)


def show(item):
    with st.chat_message("user"):
        st.text(item["question"])
    with st.chat_message("assistant"):
        if "error" in item:
            st.error(item["error"])
            return
        st.markdown(item["answer"])
        for s in item["sources"]:
            title = f"{s['source_id']} · {s['document_name']} · Chunk {s['chunk_number']}"
            with st.expander(title):
                st.caption(f"Cosine similarity {s['similarity_score']:.3f}")
                st.text(s["evidence"])
        st.caption(f"Response {item['elapsed']:.2f}s   ·   Retrieval {item['retrieval_time']:.2f}s"
                   f"   ·   Generation {item['generation_time']:.2f}s")


history = st.session_state.setdefault("history", [])
examples = {
    "Shipment escalation": "How should a delayed shipment be escalated?",
    "Warehouse procedures": "How should damaged goods be handled at a warehouse?",
    "Delivery policy": "What happens when a delivery attempt fails?",
    "Supplier agreements": "How should suppliers communicate supply disruptions?",
    "Transportation": "What transportation records should carriers maintain?",
}
selected = None
with st.sidebar:
    st.header("Policy library")
    st.caption("Select a topic to ask a sample question.")
    for topic, question in examples.items():
        if st.button(topic, use_container_width=True):
            selected = question
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        history.clear()
    st.caption("History lasts for this session. Each question is answered independently.")

st.caption("SUPPLY CHAIN   /   OPERATIONS")
st.title("Logistics policy desk")
st.write("Ask about a procedure, then open its sources to check the exact wording.")
if not history and not selected:
    st.info("Try asking “Who should I contact if a shipment arrives late?”")
for entry in history:
    show(entry)
prompt = selected or st.chat_input("Ask a logistics policy question", max_chars=1500)
if prompt and prompt.strip():
    prompt = prompt.strip()
    with st.spinner("Checking policies…"):
        try:
            entry = ask(prompt)
        except requests.HTTPError as exc:
            code = exc.response.status_code
            message = {
                403: "Check that the app has Can Query on the serving endpoint.",
                401: "Check the app’s Databricks authentication.",
                404: "Check the endpoint name and workspace.",
                429: "The request limit was reached. Try again later.",
            }.get(code, "Check the serving endpoint status and logs.")
            entry = dict(question=prompt, error=f"HTTP {code} · {message}")
        except requests.Timeout:
            entry = dict(question=prompt, error="The endpoint timed out. Try again shortly.")
        except Exception as exc:
            entry = dict(question=prompt, error=f"Could not read the endpoint response ({type(exc).__name__}). Check the app configuration and model output.")
    history.append(entry)
    st.rerun()
