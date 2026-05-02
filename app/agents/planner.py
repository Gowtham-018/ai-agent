from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config.settings import GOOGLE_API_KEY, MODEL_NAME, TEMPERATURE
from typing import Dict, Any

def planner_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Planner agent that creates a simple plan for answering the user query.

    Args:
        state: Current workflow state containing at least 'query'

    Returns:
        Updated state with 'plan' key added
    """
    # Initialize the LLM
    llm = ChatGoogleGenerativeAI(
        api_key=GOOGLE_API_KEY,
        model=MODEL_NAME,
        temperature=TEMPERATURE
    )

    # Create the planning prompt
    prompt = ChatPromptTemplate.from_template(
        "You are a planning agent for an AI assistant system. "
        "Create a simple, actionable plan to answer this user query: {query}\n\n"
        "Keep the plan concise but comprehensive. Focus on:\n"
        "- Key steps needed to answer the query\n"
        "- Information sources to consult\n"
        "- Analysis approach\n\n"
        "Plan:"
    )

    # Create and execute the chain
    chain = prompt | llm | StrOutputParser()
    plan = chain.invoke({"query": state["query"]})

    # Return updated state
    return {"plan": plan}

# Extendable features (commented for future use):
# def planner_agent_with_tools(state: Dict[str, Any], tools: list = None) -> Dict[str, Any]:
#     """Extended version with tool integration"""
#     # Future: Add tool calling capabilities
#     pass

# def planner_agent_with_memory(state: Dict[str, Any], memory: Any = None) -> Dict[str, Any]:
#     """Extended version with memory integration"""
#     # Future: Incorporate conversation history
#     pass