# Step 1: an agent with one tool.
# Install: pip install -U langgraph langchain langchain-google-genai
# Set two environment variables:
#   GOOGLE_API_KEY  - your Gemini API key
#   GEMINI_MODEL    - a current model name from Google AI Studio
import os

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

import chromadb

default_notes = os.path.join(os.path.dirname(__file__), "notes.txt")
path = os.environ.get("NOTES_FILE") or default_notes
with open(path, encoding="utf-8") as f:
    paragraphs = [p.strip() for p in f.read().split("\n\n") if p.strip()]

collection = chromadb.Client().get_or_create_collection("notes")
collection.upsert(documents=paragraphs,
                  ids=[str(i) for i in range(len(paragraphs))])


@tool
def search_notes(query: str) -> str:
    """Search the student's study notes. Use this for study questions."""
    results = collection.query(query_texts=[query], n_results=2)
    return "\n\n".join(results["documents"][0])


def agent(state: MessagesState):
    # The model reads the conversation and either answers or asks for a tool.
    rules = ("system",
             "You are a study assistant. For every question except arithmetic, "
             "you must call search_notes first, even if you already know the answer. "
             "Answer only with facts from the search results. If they don't answer "
             "the question, say the notes don't cover it and add nothing else.")
    return {"messages": [model_with_tools.invoke([rules] + state["messages"])]}
    
tools = [multiply, add, search_notes]
model = init_chat_model(os.environ["GEMINI_MODEL"], model_provider="google_genai",
                        timeout=30, max_retries=2)
model_with_tools = model.bind_tools(tools)

builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)  # go to tools, or finish
builder.add_edge("tools", "agent")  # return the tool result to the model
graph = builder.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "chat-1"}}
    while True:
        question = input("\nYou: ")
        if question.lower() == "exit":
            break
        result = graph.invoke({"messages": [{"role": "user", "content": question}]}, config)
        print("Agent:", result["messages"][-1].text)