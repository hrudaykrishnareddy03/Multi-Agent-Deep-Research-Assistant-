import os
from tavily import TavilyClient
from config import SEARCH_RESULTS


def web_search(query: str) -> list[dict]:
    """Returns [{title, url, content}]. Empty list on any failure."""
    try:
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        res = client.search(query=query, max_results=SEARCH_RESULTS)
    except Exception:
        return []
    return [{"title": r.get("title", ""), "url": r["url"],
             "content": r.get("content", "")[:1500]}
            for r in res.get("results", [])]