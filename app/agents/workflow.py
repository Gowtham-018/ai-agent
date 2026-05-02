import asyncio
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config.settings import GOOGLE_API_KEY, MODEL_NAME, TEMPERATURE
from .workflow_graph import run_langgraph_workflow, run_langgraph_workflow_stream

def run_workflow(query: str) -> str:
    """Run the multi-agent LangGraph workflow for normal response"""
    return run_langgraph_workflow(query)

async def run_workflow_stream(query: str):
    """Run the multi-agent LangGraph workflow for streaming response"""
    async for chunk in run_langgraph_workflow_stream(query):
        yield chunk