import random
import string
from typing import TypedDict

from langgraph.graph import StateGraph, END


class CounterState(TypedDict):
    n: int
    letter: str


def add(state: CounterState) -> CounterState:
    return {**state, "n": state["n"] + 1, "letter": random.choice(string.ascii_lowercase)}


def print_out(state: CounterState) -> CounterState:
    print("Current n:", state["n"], ", letter:", state["letter"])
    return state


def stop_condition(state: CounterState) -> bool:
    return state["n"] >= 13


workflow = StateGraph(CounterState)
workflow.add_node("add", add)
workflow.add_node("print_out", print_out)
workflow.add_node("stop_condition", stop_condition)
workflow.add_conditional_edges("print_out", stop_condition,
                               {True: END, False: "add"})
workflow.set_entry_point("add")
workflow.add_edge("add", "print_out")
app = workflow.compile()
result = app.invoke({"n": 0, "letter": ""})
print(result)
