# graph.py
import os
import json
import pandas as pd
from typing import List, Literal, Sequence
from typing_extensions import Annotated, TypedDict

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage, messages_from_dict
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_core.stores import BaseStore
from langchain_community.tools import TavilySearchResults
from langchain.agents import create_tool_calling_agent, AgentExecutor, Tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.graph.message import add_messages
from langchain_qwq import ChatQwQ

# Import our custom modules
from API_Tools import get_device_functions, batch_control, get_devices_per_space, get_status, add_schedule
from Objects import DeviceFunction, Device, DeviceSchedule, Intent

# --- Global Configurations ---
MODEL_NAME = "qwen-plus-2025-04-28"
csv_path = os.path.join(os.path.dirname(__file__), "data-1753766742879.csv")
device_descriptions = pd.read_csv(csv_path)

# Initialize the language model
def get_llm(api_key):
    return ChatQwQ(
        api_key=api_key,
        model=MODEL_NAME,
        max_tokens=4096,
        timeout=None,
        max_retries=2,
    )

# --- State Definition ---
class GraphState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# --- Tool Definitions ---
def run_web_search(query: str) -> str:
    # This requires TAVILY_API_KEY to be set as an environment variable
    tavily_search = TavilySearchResults(max_results=3)
    results = tavily_search.invoke(query)
    return "\n\n---\n\n".join([f"<Document href='{doc['url']}'>\n{doc['content']}\n</Document>" for doc in results])

search_tool = Tool(
    name="search_web",
    func=run_web_search,
    description="Useful for searching the web to answer general knowledge questions, look up current events, or help with open-ended queries."
)

# --- Graph Nodes ---
def detect_intent(state: GraphState, config: RunnableConfig) -> GraphState:
    # Extract config and messages
    cfg = config["configurable"]
    token, project_uuid, community_uuid, space_uuid, user_uuid = cfg["token"], cfg["project_uuid"], cfg["community_uuid"], cfg["space_uuid"], cfg["user_uuid"]
    base_store: BaseStore = cfg["base_store"]
    llm = get_llm(cfg["qwen_api_key"])

    # Fetch available devices
    devices_json = get_devices_per_space(token, project_uuid, community_uuid, space_uuid)
    if devices_json.get("statusCode") != 200:
        return {"messages": [AIMessage(f"Error fetching devices: {devices_json.get('error', 'Unknown API error')}")]}

    collected_devices = [Device(**dev) for dev in devices_json["data"]]
    base_store.put(("devices", user_uuid), user_uuid, collected_devices)

    user_msg = state["messages"][-1].content
    prompt = f"""
You are an expert smart home assistant. Analyze the user's input and classify it using a tool call for each command. Use **only the available devices** listed.
### INTENTS:
1.  **"control"**: Direct command to change a device's state.
2.  **"query"**: Ask for a device's status.
3.  **"schedule"**: A 'control' command with a specific time and day(s).
4.  **"ambiguous"**: Vague command or device not in the list.
5.  **"high_risk"**: Security-sensitive operations (unlock doors).
6.  **"conversation"**: General chat or web search queries.
---
### INSTRUCTIONS:
- Use parallel tool calls for multiple commands.
- If a device is NOT in the list, intent MUST be 'ambiguous' with the reason: `Device '[device name]' not found`.
---
### USER INPUT: "{user_msg}"
### AVAILABLE DEVICES:
{json.dumps([device.dict() for device in collected_devices], indent=2)}
    """
    llm_with_intent = llm.bind_tools([Intent], parallel_tool_calls=True)
    response = llm_with_intent.invoke(prompt)
    
    # Sanity check: if LLM fails to find a UUID, mark as ambiguous
    for tool_call in response.tool_calls:
        if tool_call["args"].get("device_uuid") is None and tool_call["args"]["Intent"] not in ["conversation", "ambiguous"]:
            tool_call["args"]["Intent"] = "ambiguous"
            tool_call["args"]["reason"] = f"Could not identify a specific device for the command: '{tool_call['args']['user_message']}'"
            
    return {"messages": [response]}

def handle_control(state: GraphState, config: RunnableConfig) -> GraphState:
    cfg = config["configurable"]
    token, user_uuid, base_store = cfg["token"], cfg["user_uuid"], cfg["base_store"]
    llm = get_llm(cfg["qwen_api_key"])
    
    intent_message = state["messages"][-1]
    devices = base_store.search(("devices", user_uuid))[0].value
    device_map = {dev.uuid: dev for dev in devices}

    user_messages = []
    for tool_call in intent_message.tool_calls:
        if tool_call["args"]["Intent"] == "control":
            device_uuid = tool_call["args"]["device_uuid"]
            if device_uuid in device_map:
                product_type = device_map[device_uuid].product_type
                user_messages.append({
                    "device_uuid": device_uuid,
                    "product_type": product_type,
                    "user_message": tool_call["args"]["user_message"]
                })

    if not user_messages:
        return {"messages": [AIMessage("No valid control commands to execute.")]}

    # Simplified description fetching
    descriptions = [f"Product Type: {msg['product_type']}, User Command: {msg['user_message']}" for msg in user_messages]
    
    system_prompt = f"""You are an IoT assistant. Convert each user command into a structured DeviceFunction tool call. Match the command to the correct `code` and `value`.
- If a command is valid, status is 'Success'.
- If a command is invalid or ambiguous, status is 'Failure' with a reason.
- Ensure the `value` data type is correct (e.g., boolean `true`, not string `"true"`).
<user_messages>
{json.dumps(user_messages, indent=2)}
</user_messages>
<device_code_descriptions>
{device_descriptions.to_string()}
</device_code_descriptions>
"""
    llm_tool_functions = llm.bind_tools(tools=[DeviceFunction], parallel_tool_calls=True)
    response = llm_tool_functions.invoke(system_prompt)
    
    results = []
    for tool_call in response.tool_calls:
        args = tool_call["args"]
        if args["status"] == "Success":
            control_response = batch_control(token, "COMMAND", [args["device_uuid"]], args["code"], args["value"])
            results.append(f"Device {args['device_uuid']}: Control successful. Response: {control_response}")
        else:
            results.append(f"Device {args['device_uuid']}: Control failed. Reason: {args['failure_reason']}")
            
    return {"messages": [AIMessage(content="\n".join(results))]}

def request_clarification(state: GraphState, config: RunnableConfig) -> GraphState:
    reasons = []
    for tool_call in state["messages"][-1].tool_calls:
        if tool_call["args"]["Intent"] == "ambiguous":
            reasons.append(f"- For command '{tool_call['args']['user_message']}': {tool_call['args']['reason']}")
    
    clarification_prompt = "I need some clarification on your request:\n" + "\n".join(reasons) + "\nPlease provide more details."
    return {"messages": [AIMessage(content=clarification_prompt)]}

def chat_node(state: GraphState, config: RunnableConfig) -> GraphState:
    cfg = config["configurable"]
    llm = get_llm(cfg["qwen_api_key"])
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful and friendly assistant. Use the search tool if you need to look up information."),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
    ])
    agent = create_tool_calling_agent(llm, [search_tool], prompt)
    agent_executor = AgentExecutor(agent=agent, tools=[search_tool], verbose=False)
    
    result = agent_executor.invoke({
        "input": state["messages"][-1].content,
        "chat_history": state["messages"][:-1]
    })
    return {"messages": [AIMessage(content=result["output"])]}

# Placeholder nodes for other intents - you would implement these similar to handle_control
def handle_query(state: GraphState, config: RunnableConfig) -> GraphState:
    # In a real implementation, you would call get_status here
    return {"messages": [AIMessage(content="Query handling is not yet implemented.")]}

def handle_schedule(state: GraphState, config: RunnableConfig) -> GraphState:
    # In a real implementation, you would call add_schedule here
    return {"messages": [AIMessage(content="Scheduling is not yet implemented.")]}

def request_confirmation(state: GraphState, config: RunnableConfig) -> GraphState:
    return {"messages": [AIMessage(content="High-risk action detected. Confirmation is required (not yet implemented).")]}

def route_message(state: GraphState) -> List[str]:
    tool_calls = state["messages"][-1].tool_calls
    if not tool_calls:
        return [END]
        
    # Using a set to handle multiple commands of the same type
    next_nodes = set()
    for tool_call in tool_calls:
        intent = tool_call["args"]["Intent"]
        if intent == "ambiguous": next_nodes.add("request_clarification")
        elif intent == "control": next_nodes.add("handle_control")
        elif intent == "query": next_nodes.add("handle_query")
        elif intent == "schedule": next_nodes.add("handle_schedule")
        elif intent == "high_risk": next_nodes.add("request_confirmation")
        elif intent == "conversation": next_nodes.add("chat_node")
    
    return list(next_nodes) if next_nodes else [END]

# --- Graph Definition ---
def create_graph():
    builder = StateGraph(GraphState)
    builder.add_node("detect_intent", detect_intent)
    builder.add_node("handle_control", handle_control)
    builder.add_node("handle_query", handle_query)
    builder.add_node("handle_schedule", handle_schedule)
    builder.add_node("request_clarification", request_clarification)
    builder.add_node("request_confirmation", request_confirmation)
    builder.add_node("chat_node", chat_node)

    builder.add_edge(START, "detect_intent")
    builder.add_conditional_edges("detect_intent", route_message)
    
    # All action nodes lead to the end
    builder.add_edge("handle_control", END)
    builder.add_edge("handle_query", END)
    builder.add_edge("handle_schedule", END)
    builder.add_edge("request_clarification", END)
    builder.add_edge("request_confirmation", END)
    builder.add_edge("chat_node", END)

    return builder.compile()