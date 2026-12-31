# LangGraph Study Agent

A study assistant that uses tools and remembers the conversation.
- Calculator tools: add and multiply
- Semantic search over notes.txt with ChromaDB
- Says when the notes don't cover a study question

Run: install requirements.txt, set GOOGLE_API_KEY and GEMINI_MODEL,
then run python agent_step1.py

link: https://langgraph-study-agent-nxy4pckrgt9xjsjsx9uamk.streamlit.app/

## Example

```
You: What is recall?
Agent: Recall is the share of actual positives that the model correctly finds.

You: What is blockchain?
Agent: The notes don't cover it.
```

It also remembers follow-up questions:

```
You: What is 23.5 times 18?
Agent: 23.5 times 18 is 423.

You: Now add 100 to that.
Agent: 423 plus 100 is 523.
```
## Evaluation
`evaluate.py` asks 10 questions: 6 covered by the notes and 4 not covered.
The first run scored 9/10: one uncovered question was answered from general
knowledge. After tightening the prompt, it scored 10/10. This is a small test,
not proof of general accuracy.

## Web app
Upload a .txt notes file and ask questions about it:
`python -m streamlit run app.py`
