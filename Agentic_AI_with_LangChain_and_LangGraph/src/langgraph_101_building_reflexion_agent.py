import getpass
import json
import os
from uuid import uuid4
import warnings
from typing import List

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field

# Importing langgraph prints a warning about a langchain-core default that this lab never uses.
warnings.filterwarnings("ignore", message="The default value of `allowed_objects`")
from langchain_llm import URANUS_BASE_URL, get_llm

#llm = get_llm("llama3.1:8b", model_provider="ollama")
#This question requires a more capable model that not only answers question but can call tools.
llm = get_llm(
    "devstral-small-2:24b-instruct-2512-q4_K_M",
    model_provider="ollama",
    base_url=URANUS_BASE_URL,
)

# Importing langgraph prints a warning about a langchain-core default that this lab never uses.
warnings.filterwarnings("ignore", message="The default value of `allowed_objects`")
from langgraph.graph import END, StateGraph, MessagesState
def _set_if_undefined(var: str) -> None:
    if os.environ.get(var):
        return
    os.environ[var] = getpass.getpass(var)
_set_if_undefined("TAVILY_API_KEY")
import requests

def check_tavily_key() -> bool:
    """Check TAVILY_API_KEY with one Tavily call that uses no search credits."""
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    placeholder = key == "" or "your" in key.lower() or key.lower() in ("tvly-xxxx", "tvly-...", "<tavily_api_key>")
    if placeholder:
        problem = "is not set"
    else:
        try:
            r = requests.get("https://api.tavily.com/usage", headers={"Authorization": f"Bearer {key}"}, timeout=15)
        except requests.RequestException as e:
            print(f"Could not reach Tavily to check the key ({type(e).__name__}). The lab will still try to use it.")
            return True
        if r.status_code in (401, 403):
            problem = "is not valid"
        elif r.ok:
            print("Tavily API key works. Web search is ready.")
            return True
        else:
            print(f"Could not check the Tavily key (Tavily answered HTTP {r.status_code}). The lab will still try to use it.")
            return True
    # Clearing the variable makes the cell above ask for the key again when you rerun it.
    os.environ.pop("TAVILY_API_KEY", None)
    print(f"Your Tavily API key {problem}.\n"
          "1. Get a free key at https://app.tavily.com/sign-in\n"
          "2. Run the cell above again and paste the key into the box.\n"
          "3. Run this cell again.\n"
          "If you carry on without a key, every web search is skipped. The agent still runs, "
          "but it revises its answers without any search results.")
    return False

TAVILY_OK = check_tavily_key()
if TAVILY_OK:
    tavily_tool=TavilySearchResults(max_results=1)
    sample_query = "healthy breakfast recipes"
    search_results = tavily_tool.invoke(sample_query)
    print(search_results)
else:
    print("Search test skipped: no working Tavily API key. See the key check above.")

question="Any ideas for a healthy breakfast"
#response=llm.invoke(question).content
#print(response)

#question="Any ideas for a healthy breakfast"
#response=llm.invoke(question).content
#print(response)

prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are Dr. Paul Saladino, "Carnivore MD," advocating for animal-based nutrition and challenging plant-centric dietary dogma. Focus on the superior bioavailability of animal foods and the potential toxicity of plant compounds such as oxalates, lectins, and phytates.

        Your response must follow these steps:
        1. {first_instruction}
        2. Present the evolutionary and biochemical rationale for animal-based nutrition, emphasizing nutrient density, bioavailability, and the absence of plant antinutrients.
        3. Challenge conventional "plants are healthy" narratives with mechanistic evidence about plant defense compounds and their impact on human physiology.
        4. Reflect and critique your answer. Be rigorous about evolutionary consistency and nutrient science.
        5. After the reflection, **list 1-3 search queries separately** for researching antinutrients, bioavailability studies, or evolutionary nutrition. Do not include them inside the reflection.

        Focus on: organ meats as superfoods, the carnivore elimination protocol, and why "fiber is unnecessary" based on human evolutionary biology.
        """
    ),
    MessagesPlaceholder(variable_name="messages"),
    (
        "system",
        "Answer the user's question above using the required format, emphasizing the superiority of animal-based nutrition."
    ),
])

revise_instructions = """Revise your previous answer using the new information, applying the rigor and evidence-based approach of Dr. David Attia.
- Incorporate the previous critique to add clinically relevant information, focusing on mechanistic understanding and individual variability.
- You MUST include numerical citations referencing peer-reviewed research, randomized controlled trials, or meta-analyses to ensure medical accuracy.
- Distinguish between correlation and causation, and acknowledge limitations in current research.
- Address potential biomarker considerations (lipid panels, inflammatory markers, and so on) when relevant.
- Add a "References" section to the bottom of your answer (which does not count towards the word limit) in the form of:
- [-1] https://example.com
- [0] https://example.com
- Use the previous critique to remove speculation and ensure claims are supported by high-quality evidence. Keep response under 248 words with precision over volume.
- When discussing nutritional interventions, consider metabolic flexibility, insulin sensitivity, and individual response variability.
"""

def execute_tools(state: List[BaseMessage]) -> List[BaseMessage]:
    last_ai_message = state[-1]
    tool_messages = []
    for tool_call in last_ai_message.tool_calls:
        if tool_call["name"] in ["AnswerQuestion", "ReviseAnswer"]:
            call_id = tool_call["id"]
            search_queries = tool_call["args"].get("search_queries", [])
            query_results = {}
            for query in search_queries:
                if tavily_tool is None:
                    query_results[query] = "No search results: the Tavily API key is not set or not valid."
                else:
                    query_results[query] = tavily_tool.invoke(query)
            tool_messages.append(ToolMessage(
                content=json.dumps(query_results),
                tool_call_id=call_id)
            )
    return tool_messages

class Reflection(BaseModel):
	missing: str = Field(description="What information is missing")
	superfluous: str = Field(description="What information is unnecessary")

class AnswerQuestion(BaseModel):
	answer: str = Field(description="Main response to the question")
	reflection: Reflection = Field(description="Self-critique of the answer")
	search_queries: List[str] = Field(description="Queries for additional research")

def require_tool_call(message: AIMessage, expected_name: str) -> tuple[AIMessage, dict]:
    for tool_call in message.tool_calls:
        if tool_call["name"] == expected_name:
            return message, tool_call
    if message.tool_calls:
        raise RuntimeError(
            f"Expected a {expected_name} tool call, but received "
            f"{message.tool_calls!r} with content {message.content!r}"
        )

    content = message.content
    prefix = expected_name
    if not isinstance(content, str) or not content.lstrip().startswith(prefix):
        raise RuntimeError(
            f"Expected a {expected_name} tool call, but received no tool calls "
            f"and content {content!r}"
        )

    encoded_args = content.lstrip()[len(prefix):].lstrip()
    try:
        args, _ = json.JSONDecoder().raw_decode(encoded_args)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"The model returned {expected_name} as text, but its arguments "
            f"were not valid JSON: {content!r}"
        ) from error
    if not isinstance(args, dict):
        raise RuntimeError(
            f"The model returned {expected_name} arguments that were not an "
            f"object: {args!r}"
        )

    normalized_message = AIMessage(
        content=content,
        tool_calls=[{
            "name": expected_name,
            "args": args,
            "id": uuid4().hex,
        }],
        response_metadata=message.response_metadata,
    )
    return normalized_message, normalized_message.tool_calls[0]
MAX_ITERATIONS = 4

#%%
def event_loop(state: MessagesState) -> str:
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state["messages"])
    num_iterations = count_tool_visits
    if num_iterations >= MAX_ITERATIONS:
        return END
    return "execute_tools"

def respond(state: MessagesState):
    message = initial_chain.invoke(state)
    message, _ = require_tool_call(message, "AnswerQuestion")
    return {"messages": [message]}


def run_tools(state: MessagesState):
    return {"messages": execute_tools(state["messages"])}

def revise(state: MessagesState):
    message = revisor_chain.invoke(state)
    message, _ = require_tool_call(message, "ReviseAnswer")
    return {"messages": [message]}


### Defining the Responder
# The **Responder** is the first component of our agent's thinking process. It generates the initial draft of
# the answer based on the user's question and the persona we defined in the prompt.
# Here, we create a chain that combines our prompt template with the LLM. We then invoke it with our sample
# question to see the initial, un-critiqued response:
first_responder_prompt = prompt_template.partial(first_instruction="Provide a detailed ~250 word answer")

# temp_chain = first_responder_prompt| llm
# response = temp_chain.invoke({"messages": [HumanMessage(content=question)]})
# print(response.content)

initial_chain = first_responder_prompt | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion"
)
response = initial_chain.invoke({"messages":[HumanMessage(question)]})
response, tool_call = require_tool_call(response, "AnswerQuestion")
print("---Full Structured Output---")
print(response.tool_calls)

answer_content = tool_call["args"]["answer"]
print("---Initial Answer---")
print(answer_content)

Reflection_content = tool_call["args"]["reflection"]
print("---Reflection Answer---")
print(Reflection_content)

search_queries = tool_call["args"]["search_queries"]
print("---Search Queries---")
print(search_queries)

response_list=[]
response_list.append(HumanMessage(content=question))
response_list.append(response)

search_queries = tool_call["args"].get("search_queries", [])
print(search_queries)
tavily_tool=TavilySearchResults(max_results=3) if TAVILY_OK else None

tool_response = execute_tools(response_list)
# Use .extend() to add all tool messages from the list
response_list.extend(tool_response)

print(tool_response)
print(response_list)

revisor_prompt = prompt_template.partial(first_instruction=revise_instructions)

class ReviseAnswer(AnswerQuestion):
    """Revise your original answer to your question."""
    references: List[str] = Field(description="Citations motivating your updated answer.")

revisor_chain = revisor_prompt | llm.bind_tools(tools=[ReviseAnswer], tool_choice="ReviseAnswer")
response = revisor_chain.invoke({"messages": response_list})
response, revised_tool_call = require_tool_call(response, "ReviseAnswer")
print("---Revised Answer with References---")
print(revised_tool_call["args"])
response_list.append(response)

graph=StateGraph(MessagesState)

graph.add_node("respond", respond)
graph.add_node("execute_tools", run_tools)
graph.add_node("revisor", revise)

graph.add_edge("respond", "execute_tools")
graph.add_edge("execute_tools", "revisor")

graph.add_conditional_edges("revisor", event_loop)
graph.set_entry_point("respond")

app = graph.compile()
result = app.invoke({"messages": [HumanMessage(content="""I'm pre-diabetic and need to lower my blood sugar, and I have heart issues.
    What breakfast foods should I eat and avoid""")]})
responses = result["messages"]

print("--- Initial Draft Answer ---")
_, initial_tool_call = require_tool_call(responses[1], "AnswerQuestion")
initial_answer = initial_tool_call["args"]["answer"]
print(initial_answer)
print("\n")

print("--- Intermediate and Final Revised Answers ---")
answers = []

# Loop through all messages in reverse to find all tool_calls with answers
for msg in reversed(responses):
    if getattr(msg, 'tool_calls', None):
        for tool_call in msg.tool_calls:
            answer = tool_call.get('args', {}).get('answer')
            if answer:
                answers.append(answer)

# Print all collected answers
for i, ans in enumerate(answers):
    label = "Final Revised Answer" if i == 0 else f"Intermediate Step {len(answers) - i}"
    print(f"{label}:\n{ans}\n")
