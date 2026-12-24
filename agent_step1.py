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

@tool
def search_notes(query: str) -> str:
    """Search the student's study notes. Use this for study questions."""
    path = os.path.join(os.path.dirname(__file__), "notes.txt")
    with open(path, encoding="utf-8") as f:
        paragraphs = [p.strip() for p in f.read().split("\n\n") if p.strip()]
    words = {w.strip("?.,!").lower() for w in query.split() if len(w) > 3}
    scored = [(sum(w in p.lower() for w in words), p) for p in paragraphs]
    best = sorted([s for s in scored if s[0] > 0], reverse=True)[:2]
    return "\n\n".join(p for _, p in best) or "Nothing found in the notes."


tools = [multiply, add, search_notes]
model = init_chat_model(os.environ["GEMINI_MODEL"], model_provider="google_genai",
                        timeout=30, max_retries=2)
model_with_tools = model.bind_tools(tools)


def agent(state: MessagesState):
    # The model reads the conversation and either answers or asks for a tool.
    rules = ("system", "For study questions, use search_notes and answer only from it. "
                       "If nothing relevant is found, say the notes don't cover it.")
    return {"messages": [model_with_tools.invoke([rules] + state["messages"])]}
    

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