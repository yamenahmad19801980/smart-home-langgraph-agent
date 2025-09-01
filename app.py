# app.py
import streamlit as st
import os
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.memory import InMemoryStore

# Import the graph creation function from our graph module
from graph import create_graph

# --- Page Configuration ---
st.set_page_config(page_title="Smart Home AI Assistant", layout="wide")
st.title("💡 Smart Home AI Assistant")

# --- Initialize Graph and Session State ---
# We compile the graph once and store it in the session state
if "graph" not in st.session_state:
    with st.spinner("Initializing assistant..."):
        st.session_state.graph = create_graph()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! How can I help you control your smart home?"}]

# --- Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Handle User Input ---
if prompt := st.chat_input("e.g., Turn on the living room light and what's the weather?"):
    # Add user message to history and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- Invoke the LangGraph Agent ---
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        with st.spinner("Thinking..."):
            # Get secrets from Streamlit's secret management
            required_secrets = ["QWEN_API_KEY", "TAVILY_API_KEY", "SYNCROW_TOKEN", "USER_UUID", "PROJECT_UUID", "COMMUNITY_UUID", "SPACE_UUID"]
            secrets = {key: st.secrets.get(key) for key in required_secrets}

            if not all(secrets.values()):
                missing = [key for key, value in secrets.items() if not value]
                st.error(f"Missing required secrets: {', '.join(missing)}. Please configure them in your Hugging Face Space settings.")
            else:
                # Set environment variables for tools that need them
                os.environ["TAVILY_API_KEY"] = secrets["TAVILY_API_KEY"]

                # Prepare the configuration for the graph run
                config: RunnableConfig = {
                    "configurable": {
                        "base_store": InMemoryStore(),
                        "qwen_api_key": secrets["QWEN_API_KEY"],
                        "token": secrets["SYNCROW_TOKEN"],
                        "user_uuid": secrets["USER_UUID"],
                        "project_uuid": secrets["PROJECT_UUID"],
                        "community_uuid": secrets["COMMUNITY_UUID"],
                        "space_uuid": secrets["SPACE_UUID"]
                    },
                    "recursion_limit": 15
                }
                
                # Prepare input for the graph
                graph_input = {"messages": [HumanMessage(content=prompt)]}

                try:
                    # Stream events from the graph for a more responsive feel (optional but good)
                    final_response = ""
                    for event in st.session_state.graph.stream(graph_input, config=config):
                        # The final output is in the last event of the stream
                        if "__end__" in event:
                            last_message = event["__end__"]["messages"][-1]
                            if hasattr(last_message, 'content'):
                                final_response = last_message.content
                            else: # Handle cases where it might be a dict
                                final_response = str(last_message)
                    
                    if not final_response:
                        final_response = "Sorry, I encountered an issue and could not get a response."

                    message_placeholder.markdown(final_response)
                    st.session_state.messages.append({"role": "assistant", "content": final_response})

                except Exception as e:
                    st.error(f"An error occurred: {e}")