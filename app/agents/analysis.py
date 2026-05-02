from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config.settings import GOOGLE_API_KEY, MODEL_NAME, TEMPERATURE
from typing import Dict, Any

def analysis_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analysis agent that provides contextual explanation and insights based on research findings.

    Args:
        state: Current workflow state containing accumulated context

    Returns:
        Updated state with 'analysis' key containing comprehensive analysis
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
        plan = state.get('plan', '')
        research = state.get('research', '')

        # Create comprehensive analysis prompt that uses full context
        analysis_prompt = f"""
        You are an analysis agent providing deep insights and contextual explanations.

        ACCUMULATED CONTEXT FROM ALL PREVIOUS AGENTS:
        {context}

        SPECIFIC INFORMATION:
        - Original Query: {query}
        - Planning: {plan}
        - Research Results: {research}

        Based on all the above information, provide a comprehensive analysis that:

        1. Synthesizes the research findings with the original query
        2. Identifies key insights and patterns
        3. Provides contextual explanations
        4. Highlights any important connections or implications
        5. Notes any gaps or areas needing further clarification

        Focus on being thorough, accurate, and helpful. If there are any errors or inconsistencies in the research, note them.
        """

        # Generate analysis
        response = llm.invoke(analysis_prompt)
        analysis_result = response.content.strip() if response.content else "Analysis generation failed"

        # Return updated state
        return {"analysis": analysis_result}

    except Exception as e:
        error_msg = f"Analysis agent error: {str(e)}"
        print(error_msg)
        return {"analysis": f"Error in analysis phase: {error_msg}"}

# Extendable features (for future enhancement):
# def analysis_agent_with_validation(state: Dict[str, Any]) -> Dict[str, Any]:
#     """Extended version with result validation"""
#     # Future: Add validation of analysis against original requirements
#     pass

# def analysis_agent_with_multiple_perspectives(state: Dict[str, Any]) -> Dict[str, Any]:
#     """Extended version providing multiple analytical perspectives"""
#     # Future: Generate analysis from different viewpoints
#     pass

# def analysis_agent_with_confidence_scoring(state: Dict[str, Any]) -> Dict[str, Any]:
#     """Extended version with confidence scores for insights"""
#     # Future: Add confidence metrics to analysis components
#     pass