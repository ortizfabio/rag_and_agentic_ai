# %%
# Define the structure of the QA state
from typing import TypedDict, Optional
from langgraph.graph import END

from langgraph.graph import StateGraph


class QAState(TypedDict):
    # 'question' stores the user's input question. It can be a string or None if not provided.
    question: Optional[str]

    # 'context' stores relevant context about the guided project, if the question pertains to it.
    # If the question isn't related to the project, this will be None.
    context: Optional[str]

    # 'answer' stores the generated response or answer. It can be None until the answer is generated.
    answer: Optional[str]

#%%
# Create an example object
qa_state_example = QAState(
    question="What is the purpose of this guided project?",
    context="This project focuses on building a chatbot using Python.",
    answer=None
)

# Print the attributes
for key, value in qa_state_example.items():
    print(f"{key}: {value}")


# %%
def input_validation_node(state):
    # Extract the question from the state, and strip any leading or trailing spaces
    question = state.get("question", "").strip()

    # If the question is empty, return an error message indicating invalid input
    if not question:
        return {"valid": False, "error": "Question cannot be empty."}

    # If the question is valid, return valid status
    return {"valid": True}


#%%
input_validation_node(qa_state_example)

#%%
def context_provider_node(state):
    question = state.get("question", "").lower()
    # Check if the question is related to the guided project
    if "langgraph" in question or "guided project" in question:
        context = (
            "This guided project is about using LangGraph, a Python library to design state-based workflows. "
            "LangGraph simplifies building complex applications by connecting modular nodes with conditional edges."
        )
        return {"context": context}
    # If unrelated, set context to null
    return {"context": None}

#%%
from langchain_ibm import ChatWatsonx

#llm = ChatWatsonx(
#    model_id="meta-llama/llama-4-maverick-17b-128e-instruct-fp8",
#    url="https://us-south.ml.cloud.ibm.com",
#    project_id="skills-network",
#)
from langchain_llm import get_llm
llm = get_llm("llama3.1:8b", model_provider="ollama")

#%%
def llm_qa_node(state):
    # Extract the question and context from the state
    question = state.get("question", "")
    context = state.get("context", None)

    # Check for missing context and return a fallback response
    if not context:
        return {"answer": "I don't have enough context to answer your question."}

    # Construct the prompt dynamically
    prompt = f"Context: {context}\nQuestion: {question}\nAnswer the question based on the provided context."

    # Use LangChain's ChatOpenAI to get the response
    try:
        response = llm.invoke(prompt)
        return {"answer": response.content.strip()}
    except Exception as e:
        return {"answer": f"An error occurred: {str(e)}"}


qa_workflow = StateGraph(QAState)
qa_workflow.add_node("InputNode", input_validation_node)
#%%
qa_workflow.add_node("ContextNode", context_provider_node)
#%%
qa_workflow.add_node("QANode", llm_qa_node)
#%%
qa_workflow.set_entry_point("InputNode")
#%%
qa_workflow.add_edge("InputNode", "ContextNode")
#%%
qa_workflow.add_edge("ContextNode", "QANode")
#%%
qa_workflow.add_edge("QANode", END)
qa_app = qa_workflow.compile()
#%%
result = qa_app.invoke({"question": "What is the weather today?"})
print(result)
#%%
result = qa_app.invoke({"question": "What is LangGraph?"})
print(result)
#%%
result = qa_app.invoke({"question": "What is the best guided project?"})
print(result)
