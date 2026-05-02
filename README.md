# Multi-Agent AI System

A comprehensive multi-agent AI system built with FastAPI, LangChain, and LangGraph.

## Features

- FastAPI backend with REST API
- Multi-agent workflow using LangGraph (Planner → Research → Analysis → Response)
- Dynamic tool selection (Calculator, RAG, Web Search)
- FAISS vector store with PDF processing
- Conversation memory management
- Streaming responses
- CORS support
- Streamlit frontend

## Quick Start

### 1. Clone and Setup
```bash
git clone <repository-url>
cd Multi_agent_CB
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Environment Variables
Create a `.env` file and replace the placeholder with your real key:
```
GOOGLE_API_KEY=YOUR_REAL_GOOGLE_API_KEY
MODEL_NAME=gemini-2.5-flash
TEMPERATURE=0.7
```

Use a valid API key from [Google AI Studio](https://makersuite.google.com/app/apikey). Do not leave `GOOGLE_API_KEY` as `your_google_api_key_here`.

### 4. Add PDF Documents (Optional)
Place PDF files in `data/pdfs/` for RAG functionality.

### 5. Run the Backend
```bash
uvicorn app.backend.main:app --reload
```

The API will be available at `http://localhost:8000`

### 6. Run the Frontend
In a new terminal:
```bash
streamlit run frontend/app.py
```

## API Endpoints

### POST /api/chat
Normal chat with complete response.

**Request:**
```json
{
  "query": "What is the capital of France?"
}
```

**Response:**
```json
{
  "response": "The capital of France is Paris."
}
```

### POST /api/chat-stream
Streaming chat with incremental response.

**Request:** Same as above

**Response:** Streamed text chunks

### GET /health
Health check endpoint.

## Architecture

```
├── FastAPI Backend
│   ├── Multi-Agent Workflow (LangGraph)
│   │   ├── Planner Agent - Creates execution plans
│   │   ├── Research Agent - Uses tools dynamically
│   │   └── Analysis Agent - Provides insights
│   │   └── Response Agent - Generates final answers
│   ├── Tools
│   │   ├── Calculator - Safe math evaluation
│   │   ├── RAG Search - Document retrieval
│   │   └── Web Search - Internet queries
│   ├── Memory - Conversation persistence
│   └── Streaming - Real-time responses
├── Vector Store (FAISS)
│   ├── PDF Processing
│   ├── Embeddings (Google AI)
│   └── Semantic Search
└── Streamlit Frontend
    ├── Chat Interface
    ├── Streaming Display
    └── Session Management
```

## Configuration

### Environment Variables
- `GOOGLE_API_KEY`: Your Google AI API key
- `MODEL_NAME`: Gemini model (default: gemini-1.5-flash)
- `TEMPERATURE`: Response creativity (default: 0.7)

### File Structure
```
Multi_agent_CB/
├── app/
│   ├── backend/          # FastAPI application
│   ├── agents/           # LangGraph agents
│   ├── tools/            # Tool implementations
│   ├── rag/              # Vector store & retrieval
│   ├── memory/           # Conversation memory
│   └── streaming/        # Streaming utilities
├── frontend/             # Streamlit UI
├── config/               # Settings
├── data/                 # PDFs and memory
├── tests/                # Unit tests
├── requirements.txt      # Dependencies
├── pyproject.toml        # Project config
├── README.md            # This file
├── .env                 # Environment vars
└── .gitignore           # Git ignore
```

## Recent Improvements

### Fixed Issues
- **Context Loss**: Enhanced state management with accumulated context across all agents
- **Tool Selection Errors**: Improved research agent with better tool calling, multiple tool support, and fallback mechanisms
- **Streaming Bugs**: Fixed streaming response handling with proper error management and response saving
- **Vector DB Loading Issues**: Added thread-safe lazy initialization, better error handling, and fallback retrievers

### Enhanced Features
- **Error Handling**: Comprehensive error handling throughout the system with graceful degradation
- **Health Checks**: Detailed health endpoint showing system status and component readiness
- **Memory Management**: Improved conversation persistence with proper error handling
- **Startup Initialization**: Proper system initialization on startup with status tracking

## Testing

Run the test suite to validate the system:

```bash
python tests/test_system.py
```

The test suite checks:
- Health endpoint functionality
- Chat endpoint responses
- Streaming endpoint operation
- Memory persistence

## Architecture Improvements

### Context Accumulation
Each agent now builds upon the accumulated context from previous agents, ensuring no information is lost in the workflow.

### Robust Tool Calling
The research agent now supports:
- Multiple tool calls in sequence
- Fallback to direct LLM responses if tool calling fails
- Better error handling for individual tool failures

### Streaming Enhancements
- Proper response collection and saving after streaming completion
- Error handling during streaming
- Better pacing and user experience

### Vector Database Resilience
- Lazy initialization prevents startup failures
- Thread-safe retriever access
- Fallback mechanisms for missing documents or API keys
- Better error recovery and user feedback

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

---

Built with ❤️ using FastAPI, LangChain, LangGraph, and Google Gemini
