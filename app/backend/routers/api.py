from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from app.backend.models.request_models import ChatRequest
from app.backend.models.response_models import ChatResponse
from app.agents.workflow import run_workflow, run_workflow_stream
from app.memory.memory_manager import save_message

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Normal chat endpoint that returns complete response"""
    try:
        # Save user message
        save_message("user", request.query)

        # Get response
        response = run_workflow(request.query)

        # Save assistant response
        save_message("assistant", response)

        return ChatResponse(response=response)

    except Exception as e:
        error_msg = f"Chat error: {str(e)}"
        save_message("assistant", error_msg)
        return ChatResponse(response=error_msg)

@router.post("/chat-stream")
async def chat_stream(request: ChatRequest):
    """Streaming chat endpoint that returns response in chunks"""
    try:
        # Save user message
        save_message("user", request.query)

        # For streaming, we collect the full response to save it after completion
        full_response = []
        response_completed = False

        async def stream_generator():
            nonlocal full_response, response_completed
            try:
                async for chunk in run_workflow_stream(request.query):
                    full_response.append(chunk)
                    yield chunk

                # Mark as completed and save the full response
                response_completed = True
                complete_response = "".join(full_response)
                save_message("assistant", complete_response)

            except Exception as stream_error:
                error_chunk = f"\n\nError during streaming: {str(stream_error)}"
                yield error_chunk
                save_message("assistant", error_chunk)
                response_completed = True

        # Return streaming response
        return StreamingResponse(
            stream_generator(),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache"}
        )

    except Exception as e:
        error_msg = f"Streaming chat setup error: {str(e)}"
        save_message("assistant", error_msg)
        return StreamingResponse([error_msg], media_type="text/plain")