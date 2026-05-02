import streamlit as st
import requests
import json
import time

st.title("🤖 Multi-Agent AI Chat System")

st.sidebar.header("⚙️ Settings")
api_base_url = st.sidebar.text_input("API Base URL", "http://localhost:8000")
use_streaming = st.sidebar.checkbox("Use Streaming Response", value=True)

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
st.subheader("💬 Chat History")
chat_container = st.container()

with chat_container:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# Chat input
st.subheader("💭 Ask a Question")
query = st.chat_input("Enter your question here...")

if query:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": query})

    # Display user message
    with chat_container:
        with st.chat_message("user"):
            st.markdown(query)

    # Prepare for assistant response
    with chat_container:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()

    try:
        if use_streaming:
            # Streaming response
            full_response = ""
            response = requests.post(
                f"{api_base_url}/api/chat-stream",
                json={"query": query},
                stream=True,
                timeout=60
            )

            if response.status_code == 200:
                for chunk in response.iter_content(chunk_size=1, decode_unicode=True):
                    if chunk:
                        full_response += chunk
                        response_placeholder.markdown(full_response + "▌")
                        time.sleep(0.01)  # Small delay for smooth display

                # Final display without cursor
                response_placeholder.markdown(full_response)
            else:
                error_msg = f"❌ Error: {response.status_code} - {response.text}"
                response_placeholder.error(error_msg)
                full_response = error_msg

        else:
            # Normal response
            response = requests.post(
                f"{api_base_url}/api/chat",
                json={"query": query},
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                full_response = result.get("response", "No response received")
                response_placeholder.markdown(full_response)
            else:
                error_msg = f"❌ Error: {response.status_code} - {response.text}"
                response_placeholder.error(error_msg)
                full_response = error_msg

        # Add assistant response to history
        st.session_state.messages.append({"role": "assistant", "content": full_response})

    except requests.exceptions.RequestException as e:
        error_msg = f"❌ Connection Error: {str(e)}"
        with chat_container:
            with st.chat_message("assistant"):
                st.error(error_msg)
        st.session_state.messages.append({"role": "assistant", "content": error_msg})

    except Exception as e:
        error_msg = f"❌ Unexpected Error: {str(e)}"
        with chat_container:
            with st.chat_message("assistant"):
                st.error(error_msg)
        st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Clear chat button
if st.sidebar.button("🗑️ Clear Chat History"):
    st.session_state.messages = []
    st.rerun()

# Display stats
st.sidebar.subheader("📊 Stats")
st.sidebar.write(f"Messages: {len(st.session_state.messages)}")

# Footer
st.markdown("---")
st.markdown("*Built with FastAPI, LangChain, LangGraph, and Google Gemini*")