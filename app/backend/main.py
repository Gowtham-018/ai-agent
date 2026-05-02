from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.backend.routers.api import router

app = FastAPI(
    title="Multi-Agent AI System API",
    description="FastAPI backend for multi-agent AI system with LangGraph integration",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(router, prefix="/api", tags=["chat"])

@app.on_event("startup")
async def startup_event():
    """Initialize system components on startup"""
    try:
        # Test workflow initialization
        from app.agents.workflow_graph import workflow_graph
        if workflow_graph is not None:
            app.state.workflow_ready = True
            print("Workflow graph initialized successfully")
        else:
            app.state.workflow_ready = False
            print("Warning: Workflow graph failed to initialize")

        # Test RAG retriever initialization (lazy, so just import)
        from app.tools.rag_tool import get_rag_retriever
        print("RAG system ready for lazy initialization")

    except Exception as e:
        print(f"Startup initialization error: {e}")
        app.state.workflow_ready = False

@app.get("/")
async def root():
    return {"message": "Multi-Agent AI System API", "status": "running"}

@app.get("/health")
async def health_check():
    """Health check endpoint with system status"""
    import os
    from config.settings import GOOGLE_API_KEY

    health_status = {
        "status": "healthy",
        "services": {
            "api": "running",
            "llm": "configured" if GOOGLE_API_KEY else "not_configured",
            "workflow": "initialized" if hasattr(app, 'state') and app.state.get('workflow_ready', False) else "initializing"
        },
        "version": "1.0.0"
    }

    # Check for any critical issues
    issues = []

    if not GOOGLE_API_KEY:
        issues.append("Google API key not configured")
        health_status["status"] = "degraded"

    # Check if workflow is ready (this would be set during startup)
    try:
        from app.agents.workflow_graph import workflow_graph
        if workflow_graph is None:
            issues.append("Workflow graph not initialized")
            health_status["status"] = "unhealthy"
        else:
            health_status["services"]["workflow"] = "ready"
    except Exception as e:
        issues.append(f"Workflow initialization error: {str(e)}")
        health_status["status"] = "unhealthy"

    if issues:
        health_status["issues"] = issues

    return health_status