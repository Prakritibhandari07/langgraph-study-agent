import hashlib
import os
import re

import chromadb
import streamlit as st
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

RULES = (
    "You are a study assistant. For every question except arithmetic, you must call "
    "search_notes first, even if you already know the answer. Answer only with facts "
    "from the search results. If they don't answer the question, say the notes don't "
    "cover it and add nothing else."
)


@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


def build_agent(paragraphs, notes_id):
    collection = chromadb.Client().get_or_create_collection(f"notes-{notes_id}")
    collection.upsert(documents=paragraphs, ids=[str(i) for i in range(len(paragraphs))])

    @tool
    def search_notes(query: str) -> str:
        """Search the student's study notes. Use this for study questions."""
        results = collection.query(query_texts=[query], n_results=min(2, len(paragraphs)))
        return "\n\n".join(results["documents"][0])

    tools = [add, multiply, search_notes]
    model = init_chat_model(
        os.environ["GEMINI_MODEL"],
        model_provider="google_genai",
        timeout=30,
        max_retries=2,
    ).bind_tools(tools)

    def agent(state: MessagesState):
        return {"messages": [model.invoke([("system", RULES)] + state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=InMemorySaver())


st.title("Study Agent")
uploaded = st.file_uploader("Upload your notes (.txt, blank line between topics)", type="txt")
if uploaded is None:
    st.info("Upload a notes file to start.")
    st.stop()

text = uploaded.getvalue().decode("utf-8-sig", errors="replace")
paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", text) if p.strip()]
if not paragraphs:
    st.warning("That file is empty.")
    st.stop()

# Build a new agent and a fresh chat only when the notes change.
notes_id = hashlib.md5(text.encode()).hexdigest()
if st.session_state.get("notes_id") != notes_id:
    st.session_state.agent = build_agent(paragraphs, notes_id)
    st.session_state.history = []
    st.session_state.notes_id = notes_id

for role, message in st.session_state.history:
    st.chat_message(role).write(message)

question = st.chat_input("Ask about your notes")
if question:
    st.chat_message("user").write(question)
    config = {"configurable": {"thread_id": notes_id}}
    try:
        with st.spinner("Thinking..."):
            result = st.session_state.agent.invoke(
                {"messages": [{"role": "user", "content": question}]}, config
            )
        answer = result["messages"][-1].text
    except Exception as error:
        st.error(f"Couldn't get an answer ({type(error).__name__}). Please try again.")
    else:
        st.chat_message("assistant").write(answer)
        st.session_state.history += [("user", question), ("assistant", answer)]
