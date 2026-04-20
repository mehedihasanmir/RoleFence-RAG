import json
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph.message import add_messages

from app.tools.document_retriever import document_retriever
from app.tools.web_search import web_search
from app.tools.structured_output import structured_output
from app.core.config import get_settings
from app.core.logging import logger

settings = get_settings()

# ─── Tools ───────────────────────────────────────────────────────────────────

TOOLS = [document_retriever, web_search, structured_output]

# ─── LLM ─────────────────────────────────────────────────────────────────────

llm = ChatOpenAI(
    model=settings.openai_model,
    temperature=0,
    api_key=settings.openai_api_key,
).bind_tools(TOOLS)

# ─── System Prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise, helpful AI assistant with access to a document knowledge base and the web.

## Your workflow (always follow this order):
1. Use `document_retriever` first to search the knowledge base.
2. If the knowledge base has no relevant info, use `web_search`.
3. After gathering information, ALWAYS use `structured_output` to format your final answer.

## Rules:
- Never make up information. Only answer from retrieved context.
- If you cannot find the answer, say so clearly — do not hallucinate.
- Always cite sources in the `structured_output` tool call.
- Keep answers clear, concise, and grounded in evidence.
"""

# ─── State ───────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    retry_count: int


# ─── Nodes ───────────────────────────────────────────────────────────────────

tool_node = ToolNode(TOOLS)


def agent_node(state: AgentState) -> AgentState:
    messages = state["messages"]
    logger.info(f"[Agent] Processing message #{len(messages)}")

    # Add system prompt if first message
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = llm.invoke(messages)
    logger.info(f"[Agent] Response type: {type(response).__name__}")

    return {"messages": messages + [response], "retry_count": state.get("retry_count", 0)}


def should_continue(state: AgentState) -> str:
    """
    Route: if last message has tool calls → go to tools node.
    Otherwise → end.
    """
    last_message = state["messages"][-1]
    retry_count = state.get("retry_count", 0)

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        if retry_count >= 3:
            logger.warning("[Agent] Max retries reached. Ending.")
            return END
        return "tools"

    return END


# ─── Graph ────────────────────────────────────────────────────────────────────

def build_agent() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")

    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END},
    )

    graph.add_edge("tools", "agent")

    return graph.compile()


# ─── Run ──────────────────────────────────────────────────────────────────────

agent_graph = build_agent()


def run_agent(query: str) -> dict:
    """
    Run the agent with a query.
    Returns parsed structured output dict.
    """
    logger.info(f"[Agent] Running query: {query[:100]}")

    initial_state = {
        "messages": [HumanMessage(content=query)],
        "retry_count": 0,
    }

    result = agent_graph.invoke(initial_state)
    messages = result["messages"]

    # Extract structured output from last tool result
    for msg in reversed(messages):
        if hasattr(msg, "content") and isinstance(msg.content, str):
            try:
                parsed = json.loads(msg.content)
                if "answer" in parsed:
                    return parsed
            except (json.JSONDecodeError, TypeError):
                continue

    # Fallback: return last AI message content
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            return {"answer": msg.content, "sources": [], "confidence": "low", "grounded": False}

    return {"answer": "Unable to generate a response.", "sources": [], "confidence": "low", "grounded": False}
