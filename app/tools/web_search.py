from langchain_community.tools import DuckDuckGoSearchRun
from typing import Optional

def web_search(query: str) -> str:
    """
    Web search tool using DuckDuckGo.

    Args:
        query: Search query string

    Returns:
        Search results or error message
    """
    try:
        # Initialize DuckDuckGo search tool
        search_tool = DuckDuckGoSearchRun()

        # Execute search
        result = search_tool.invoke(query)

        if not result or result.strip() == "":
            return f"No search results found for query: '{query}'"

        # Format the result
        formatted_result = f"Web search results for '{query}':\n\n{result}"

        return formatted_result

    except Exception as e:
        error_msg = str(e).lower()

        # Handle specific error types
        if "blocked" in error_msg or "rate limit" in error_msg:
            return "Web search is currently blocked or rate limited. Please try again later or use alternative search methods."
        elif "network" in error_msg or "connection" in error_msg:
            return "Network error: Unable to connect to search service. Please check your internet connection."
        elif "timeout" in error_msg:
            return "Search request timed out. Please try again with a simpler query."
        else:
            return f"Search error: {str(e)}. Please try again or use alternative search methods."

# Alternative implementation using requests (if DuckDuckGo is blocked)
def web_search_fallback(query: str) -> str:
    """
    Fallback web search using direct HTTP requests to DuckDuckGo.

    Args:
        query: Search query string

    Returns:
        Search results or error message
    """
    try:
        import requests
        from bs4 import BeautifulSoup

        # DuckDuckGo search URL
        search_url = f"https://duckduckgo.com/html/?q={query}"

        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }

        response = requests.get(search_url, headers=headers, timeout=10)

        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')

            # Extract search results
            results = []
            for result in soup.find_all('div', class_='result'):
                title_elem = result.find('a', class_='result__a')
                snippet_elem = result.find('a', class_='result__snippet')

                if title_elem and snippet_elem:
                    title = title_elem.get_text().strip()
                    snippet = snippet_elem.get_text().strip()
                    results.append(f"Title: {title}\nSnippet: {snippet}\n")

            if results:
                return f"Web search results for '{query}':\n\n" + "\n".join(results[:5])  # Limit to 5 results
            else:
                return f"No results found for query: '{query}'"
        else:
            return f"Search failed with status code: {response.status_code}"

    except ImportError:
        return "BeautifulSoup not available for fallback search"
    except requests.exceptions.RequestException as e:
        return f"Network error in fallback search: {str(e)}"
    except Exception as e:
        return f"Fallback search error: {str(e)}"

# For use as a LangChain tool
if __name__ == "__main__":
    # Test the web search
    test_queries = [
        "What is FastAPI?",
        "Latest news about AI",
        "Python programming tutorials"
    ]

    for query in test_queries:
        print(f"Query: {query}")
        result = web_search(query)
        print(f"Result: {result[:200]}...")  # Truncate for display
        print("-" * 50)