from typing import Annotated, TypedDict
from datetime import date

from databricks_langchain import ChatDatabricks

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from langgraph.graph import (
    StateGraph,
    START
)

from langgraph.graph.message import add_messages

from langgraph.prebuilt import (
    ToolNode,
    tools_condition
)

import importlib.util
import sys

PROJECT_PATH = "/Workspace/Intelligent_Supply_Chain/LangGraph_Agent"


def load_deployment_module(module_name, filename):
    spec = importlib.util.spec_from_file_location(
        f"deployment.{module_name}",
        f"{PROJECT_PATH}/{filename}"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sql_tools = load_deployment_module(
    "sql_tools", "tools/sql_tools.py"
).sql_tools
shipment_delay_tool = load_deployment_module(
    "ml_tools", "tools/ml_tools.py"
).shipment_delay_tool
logistics_policy_tool = load_deployment_module(
    "rag_tools", "deployment/rag_tools.py"
).logistics_policy_tool

LLM_ENDPOINT = "databricks-llama-4-maverick"


# =====================================================
# REGISTER ALL SIX TOOLS
# =====================================================

agent_tools = [
    *sql_tools,
    shipment_delay_tool,
    logistics_policy_tool
]


# =====================================================
# SYSTEM PROMPT
# =====================================================

SYSTEM_PROMPT = """
PASTE YOUR FINAL VALIDATED SYSTEM PROMPT
FROM 05_LangGraph_Agent HERE
"""


# =====================================================
# CONFIGURE ORCHESTRATION LLM
# =====================================================

llm = ChatDatabricks(
    endpoint=LLM_ENDPOINT,
    temperature=0,
    max_tokens=4096
)

llm_with_tools = llm.bind_tools(agent_tools)


# =====================================================
# AGENT STATE
# =====================================================

class AgentState(TypedDict):

    messages: Annotated[list, add_messages]


# =====================================================
# AGENT NODE
# =====================================================

def agent_node(state):

    system_message = SystemMessage(
        content=(
            SYSTEM_PROMPT
            + f"\nCurrent assessment date: {date.today().isoformat()}"
        )
    )

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {
        "messages": [response]
    }


# =====================================================
# BUILD LANGGRAPH WORKFLOW
# =====================================================

workflow = StateGraph(AgentState)

workflow.add_node(
    "agent",
    agent_node
)

workflow.add_node(
    "tools",
    ToolNode(agent_tools)
)

workflow.add_edge(
    START,
    "agent"
)

workflow.add_conditional_edges(
    "agent",
    tools_condition
)

workflow.add_edge(
    "tools",
    "agent"
)

logistics_agent = workflow.compile()


# =====================================================
# REUSABLE AGENT INVOCATION
# =====================================================

def invoke_agent(question):

    return logistics_agent.invoke(
        {
            "messages": [
                HumanMessage(content=question)
            ]
        },
        config={
            "recursion_limit": 25
        }
    )