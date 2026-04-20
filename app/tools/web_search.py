from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from app.core.logging import logger

_search = DuckDuckGoSearchRun()


@tool
def web_search(query: str) -> str:
    """
    Search the web for current or general information not in the document base.
    Use this when the user asks about recent events, news, or topics unlikely
    to be in the ingested documents.

    Args:
        query: Search query string.

    Returns:
        Web search results as a formatted string.
    """
    try:
        logger.info(f"[Tool: web_search] Query: {query[:80]}")
        result = _search.run(query)
        logger.info(f"[Tool: web_search] Got result ({len(result)} chars)")
        return result
    except Exception as e:
        logger.error(f"[Tool: web_search] Error: {e}")
        return f"Web search failed: {str(e)}. Please try rephrasing."
