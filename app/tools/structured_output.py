import json
from langchain.tools import tool
from app.core.logging import logger


@tool
def structured_output(
    answer: str,
    sources: str,
    confidence: str = "medium",
) -> str:
    """
    Format the final answer into a structured JSON response.
    Always use this tool LAST after gathering all information.

    Args:
        answer: The complete answer to the user's question.
        sources: Comma-separated list of source documents used.
        confidence: Confidence level — 'high', 'medium', or 'low'.

    Returns:
        JSON string with structured response.
    """
    try:
        source_list = [s.strip() for s in sources.split(",") if s.strip()]

        output = {
            "answer": answer,
            "sources": source_list,
            "confidence": confidence,
            "grounded": len(source_list) > 0,
        }

        logger.info(f"[Tool: structured_output] Formatted answer ({len(answer)} chars)")
        return json.dumps(output, ensure_ascii=False)

    except Exception as e:
        logger.error(f"[Tool: structured_output] Error: {e}")
        return json.dumps({"answer": answer, "sources": [], "confidence": "low", "grounded": False})
