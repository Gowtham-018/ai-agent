from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from config.settings import GOOGLE_API_KEY, MODEL_NAME, TEMPERATURE
from typing import Dict, Any
from app.tools.calculator import calculator as calc_function
from app.tools.rag_tool import rag_search as rag_function
from app.tools.web_search import web_search as web_function

# Define available tools

@tool
def calculator(expression: str) -> str:
    """
    Calculate mathematical expressions safely.

    Args:
        expression: Mathematical expression to evaluate

    Returns:
        Calculation result as string
    """
    return calc_function(expression)

@tool
def web_search(query: str) -> str:
    """
    Search the web for information.

    Args:
        query: Search query string

    Returns:
        Search results summary
    """
    return web_function(query)

@tool
def rag_search(query: str) -> str:
    """
    Search the vector database for relevant information using RAG.

    Args:
        query: Search query for document retrieval

    Returns:
        Relevant documents or information from vector store
    """
    return rag_function(query)

def research_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Research agent that dynamically selects and uses tools based on LLM decision.

    Args:
        state: Current workflow state containing 'query', 'plan', and accumulated context

    Returns:
        Updated state with 'research' key containing tool results
    """
    try:
        # Initialize LLM with tool calling capability
        llm = ChatGoogleGenerativeAI(
            api_key=GOOGLE_API_KEY,
            model=MODEL_NAME,
            temperature=TEMPERATURE
        )

        # Bind tools to the LLM
        llm_with_tools = llm.bind_tools([calculator, web_search, rag_search])

        # Enhanced research prompt with context awareness
        context = state.get('context', '')
        plan = state.get('plan', 'No plan provided')
        query = state['query']

        research_prompt = f"""
        You are a research agent in a multi-agent system. Use the available context and plan to decide which tool(s) to use.

        CONTEXT FROM PREVIOUS AGENTS:
        {context}

        EXECUTION PLAN:
        {plan}

        ORIGINAL QUERY:
        {query}

        Available tools:
        - calculator: For mathematical calculations, equations, and numerical computations
        - web_search: For current information, news, facts, or web-based research
        - rag_search: For retrieving information from uploaded documents or knowledge base

        Instructions:
        1. Analyze the query and plan to determine what information is needed
        2. Choose the most appropriate tool(s) for the task
        3. If multiple tools are needed, you can call them sequentially
        4. Be specific about what you want each tool to search for or calculate
        5. Consider the context from previous agents to avoid redundant work

        Select and use the appropriate tool(s) to gather the required information.
        """

        research_result = ""

        # Try tool calling first
        try:
            response = llm_with_tools.invoke(research_prompt)

            # Check if LLM decided to use tools
            if response.tool_calls:
                tool_results = []

                # Process all tool calls
                for tool_call in response.tool_calls:
                    tool_name = tool_call['name']
                    tool_args = tool_call['args']

                    try:
                        # Execute the appropriate tool
                        if tool_name == 'calculator':
                            result = calculator.invoke(tool_args)
                            tool_results.append(f"Calculator result: {result}")
                        elif tool_name == 'web_search':
                            result = web_search.invoke(tool_args)
                            tool_results.append(f"Web search result: {result}")
                        elif tool_name == 'rag_search':
                            result = rag_search.invoke(tool_args)
                            tool_results.append(f"RAG search result: {result}")
                        else:
                            tool_results.append(f"Unknown tool '{tool_name}': {tool_args}")
                    except Exception as tool_error:
                        tool_results.append(f"Error with {tool_name}: {str(tool_error)}")

                research_result = "\n\n".join(tool_results)
            else:
                # Fallback: LLM provided direct response
                research_result = response.content.strip() if response.content else "No tool selected, using direct response"

        except Exception as tool_error:
            # If tool calling fails, try direct LLM response
            fallback_prompt = f"""
            Tool calling failed. Please provide research information directly based on:

            Query: {query}
            Plan: {plan}
            Context: {context}

            Provide relevant research information or analysis.
            """
            try:
                fallback_response = llm.invoke(fallback_prompt)
                research_result = f"Fallback research (tool calling failed): {fallback_response.content}"
            except Exception as fallback_error:
                research_result = f"Research failed: Tool error ({str(tool_error)}) and fallback error ({str(fallback_error)})"

        # Ensure we have some result
        if not research_result.strip():
            research_result = "Research completed but no specific results generated."

        # Return updated state
        return {"research": research_result}

    except Exception as e:
        error_msg = f"Research agent error: {str(e)}"
        print(error_msg)
        return {"research": f"Error in research phase: {error_msg}"}

# Extendable features (for future enhancement):
# - Add more specialized tools (database queries, API calls, etc.)
# - Implement tool chaining (use multiple tools sequentially)
# - Add tool result validation and retry logic
# - Integrate with actual search APIs and vector databases