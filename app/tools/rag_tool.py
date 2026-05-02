from typing import List, Dict, Any, Optional
from app.rag.retriever import get_retriever
import threading

# Thread-safe lazy initialization of retriever
retriever = None
retriever_lock = threading.Lock()
retriever_initialized = False

def get_rag_retriever():
    """Get or initialize the RAG retriever with thread safety"""
    global retriever, retriever_initialized

    if retriever_initialized:
        return retriever

    with retriever_lock:
        if not retriever_initialized:
            try:
                retriever_instance = get_retriever()
                retriever = retriever_instance.initialize_retriever()
                retriever_initialized = True
                print("RAG retriever initialized successfully")
            except Exception as e:
                # If initialization fails (e.g., no API key, no documents), log and return None
                print(f"RAG retriever initialization failed: {e}")
                retriever = None
                retriever_initialized = True  # Don't try again

    return retriever

def rag_search(query: str) -> str:
    """
    RAG search tool that retrieves relevant information from document store.

    Args:
        query: Search query for document retrieval

    Returns:
        Combined text from relevant document chunks or error message
    """
    try:
        # Get retriever (lazy initialization)
        rag_retriever = get_rag_retriever()
        if rag_retriever is None:
            return "RAG search is not available (no documents loaded or API key not configured)"

        # Validate query
        if not query or not query.strip():
            return "Empty query provided to RAG search"

        # Retrieve relevant documents with error handling
        try:
            docs = rag_retriever.invoke(query)
        except Exception as retrieval_error:
            return f"RAG retrieval failed: {str(retrieval_error)}"

        if not docs:
            return f"No relevant documents found for query: '{query}'"

        # Combine document chunks with better formatting
        combined_text = f"RAG Search Results for: '{query}'\n"
        combined_text += "=" * 50 + "\n\n"

        sources = set()

        for i, doc in enumerate(docs, 1):
            try:
                content = doc.page_content
                metadata = doc.metadata

                combined_text += f"--- Document {i} ---\n"
                combined_text += f"Content: {content}\n"

                # Add metadata if available
                if metadata:
                    source = metadata.get("source", "unknown")
                    page = metadata.get("page", "unknown")
                    combined_text += f"Source: {source}, Page: {page}\n"

                sources.add(source)
                combined_text += "\n"

            except Exception as doc_error:
                combined_text += f"--- Document {i} (Error processing) ---\n"
                combined_text += f"Error: {str(doc_error)}\n\n"

        # Add sources summary
        if sources:
            combined_text += f"\nSources consulted: {', '.join(sources)}\n"

        return combined_text

    except Exception as e:
        error_msg = f"RAG search error: {str(e)}"
        print(error_msg)
        return error_msg

        # Add source summary
        if sources:
            combined_text += f"\nSources: {', '.join(sorted(sources))}"

        return combined_text.strip()

    except Exception as e:
        return f"Error during RAG search: {str(e)}"

# For use as a LangChain tool
if __name__ == "__main__":
    # Test the RAG search
    test_queries = [
        "What is machine learning?",
        "Tell me about Python",
        "AI frameworks"
    ]

    for query in test_queries:
        print(f"Query: {query}")
        print(f"Result: {rag_search(query)}")
        print("-" * 50)