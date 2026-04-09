# backend/graph.py

from langgraph.graph import StateGraph
from typing import TypedDict
from rag import ask


class State(TypedDict):
    question: str
    answer: str


def chat_node(state: State):
    answer = ask(state["question"])
    return {"answer": answer}


builder = StateGraph(State)
builder.add_node("chat", chat_node)
builder.set_entry_point("chat")

graph = builder.compile()