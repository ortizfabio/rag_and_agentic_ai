import warnings
from typing import TypedDict, Annotated, Sequence

from langchain_core.messages import HumanMessage, BaseMessage, ToolMessage

from src.langchain_llm import get_llm, LLMSTUDIO_BASE_URL
from langgraph.graph import add_messages

from src.langgraph_101_build_reasoning_acting_ai_agents_2 import chat_prompt, search, search_tool

warnings.filterwarnings('ignore')

from langchain.tools import tool
import json

llm = get_llm(
    "gpt-oss-20b",
    model_provider="openai",
    base_url=LLMSTUDIO_BASE_URL,
    api_key="lm-studio",  # any non-empty string; LM Studio ignores it
)

# %%

class AgentState(TypedDict):
    """The state of the agent."""

    # add_messages is a reducer
    # See https://langchain-ai.github.io/langgraph/concepts/low_level/#reducers
    messages: Annotated[Sequence[BaseMessage], add_messages]


@tool
def calculator_tool(expression: str) -> str:
    """
    Safely evaluate mathematical expressions.

    :param expression: A mathematical expression as a string (e.g., "2 + 3 * 4")
    :return: The result of the calculation
    """
    # TODO: Implement safe mathematical evaluation
    # Hint: You can use ast.literal_eval for simple expressions
    # or create a safe evaluator for more complex math
    return eval(expression)

# TODO: Add calculator_tool to your tools list
# TODO: Test with the agent: "What's 15% of 250 plus the square root of 144?"

# %

@tool
def news_summarizer_tool(news_content: str) -> str:
    """
    Summarize news articles from search results.

    :param news_content: Raw news content or search results
    :return: A formatted summary of the news
    """
    # TODO: Parse the news content
    # TODO: Extract key information (headlines, dates, main points)
    # TODO: Format into a readable summary
    # Hint: You might want to split by articles and process each one
    return search.invoke(news_content)

# TODO: Add to tools list and test with:
# "Find recent AI news and summarize the top 3 articles"
#%%

#%%
def print_stream(stream):
    """Helper function for formatting the stream nicely."""
    for s in stream :
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

tools=[search_tool, calculator_tool, news_summarizer_tool]

tools_by_name={ tool.name:tool for tool in tools}

# Bind the model to THIS file's tools; the model_react from _2 only knows _2's tools
model_react = chat_prompt | llm.bind_tools(tools)
#%%
def tool_node(state: AgentState):
    """Execute all tool calls from the last message in the state."""
    outputs = []
    for tool_call in state["messages"][-1].tool_calls:
        tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        outputs.append(
            ToolMessage(
                content=json.dumps(tool_result),
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )
        )
    return {"messages": outputs}

#%%
def call_model(state: AgentState):
    """Invoke the model with the current conversation state."""
    response = model_react.invoke({"scratch_pad": state["messages"]})
    return {"messages": [response]}

#%%
def should_continue(state: AgentState):
    """Determine whether to continue with tool use or end the conversation."""
    messages = state["messages"]
    last_message = messages[-1]
    # If there is no function call, then we finish
    if not last_message.tool_calls:
        return "end"
    # Otherwise if there is, we continue
    else:
        return "continue"

#%%
def should_continue(state: AgentState):
    """Determine whether to continue with tool use or end the conversation."""
    messages = state["messages"]
    last_message = messages[-1]
    # If there is no function call, then we finish
    if not last_message.tool_calls:
        return "end"
    # Otherwise if there is, we continue
    else:
        return "continue"

#%%
from langgraph.graph import StateGraph, END

# Define a new graph
workflow = StateGraph(AgentState)

# Define the two nodes we will cycle between
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

# Add edges between nodes
workflow.add_edge("tools", "agent")  # After tools, always go back to agent

# Add conditional logic
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tools",  # If tools needed, go to tools node
        "end": END,          # If done, end the conversation
    },
)

# Set entry point
workflow.set_entry_point("agent")

# Compile the graph
graph = workflow.compile()

# Exercise 1 Test
inputs = {"messages": [HumanMessage(content="Calculate 15% of 250 plus the square root of 144")]}
print_stream(graph.stream(inputs, stream_mode="values"))

#%%
# Exercise 2 Test
inputs = {"messages": [HumanMessage(content="Find recent AI news and summarize the top 3 articles")]}
print_stream(graph.stream(inputs, stream_mode="values"))


