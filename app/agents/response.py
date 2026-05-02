from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config.settings import GOOGLE_API_KEY, MODEL_NAME, TEMPERATURE
from typing import Dict, Any

def response_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Response agent that generates the final user-friendly response based on all previous work.

    Args:
        state: Current workflow state containing accumulated context

    Returns:
        Updated state with 'response' key containing the final user response
    """
    try:
        # Initialize the LLM
        llm = ChatGoogleGenerativeAI(
            api_key=GOOGLE_API_KEY,
            model=MODEL_NAME,
            temperature=TEMPERATURE
        )

        # Get accumulated context
        context = state.get('context', '')
        query = state.get('query', '')
        analysis = state.get('analysis', '')

        # Create response generation prompt using full context
        response_prompt = f"""
        You are a response agent creating the final answer for a user query.

        FULL CONTEXT FROM ALL AGENTS:
        {context}

        SPECIFIC ANALYSIS:
        {analysis}

        ORIGINAL USER QUERY:
        {query}

        Based on all the context and analysis above, generate a clear, user-friendly, and comprehensive final response that:

        1. Directly answers the user's original query
        2. Incorporates insights from all agents (planning, research, analysis)
        3. Is well-structured and easy to understand
        4. Includes relevant facts, explanations, and context
        5. Acknowledges any limitations or uncertainties
        6. Provides actionable information when appropriate

        Ensure the response is natural, conversational, and directly addresses what the user asked for.
        """

        # Generate final response
        response = llm.invoke(response_prompt)
        final_response = response.content.strip() if response.content else "Response generation failed"

        # Return updated state
        return {"response": final_response}

    except Exception as e:
        error_msg = f"Response agent error: {str(e)}"
        print(error_msg)
        return {"response": f"Error generating final response: {error_msg}"}

# Extendable features (for future enhancement):
# def response_agent_with_formatting(state: Dict[str, Any], format_type: str = "text") -> Dict[str, Any]:
#     """Extended version with different output formats (markdown, html, etc.)"""
#     # Future: Support different response formats
#     pass

# def response_agent_with_personalization(state: Dict[str, Any], user_preferences: Dict = None) -> Dict[str, Any]:
#     """Extended version with personalized responses"""
#     # Future: Adapt response style based on user preferences
#     pass

# def response_agent_with_multilingual(state: Dict[str, Any], language: str = "en") -> Dict[str, Any]:
#     """Extended version supporting multiple languages"""
#     # Future: Generate responses in different languages
#     pass