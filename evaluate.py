import time

from agent_step1 import graph

# (question, word expected in a correct answer). None means "not in the notes".
TESTS = [
    ("What is overfitting?", "training"),
    ("Why might a model do badly on new data?", "overfit"),
    ("What is precision?", "positive"),
    ("Out of everything predicted positive, what share is right called?", "precision"),
    ("What is recall?", "positive"),
    ("What do we call the fraction of real positives a model catches?", "recall"),
    ("What is blockchain?", None),
    ("What is a binary search tree?", None),
    ("Explain database normalization.", None),
    ("What is underfitting?", None),
]
REFUSALS = ["cover", "nothing relevant", "no information", "not mention", "not include"]

passed = finished = 0
for number, (question, expected) in enumerate(TESTS, start=1):
    # A new thread for each question, so earlier answers don't leak into it.
    config = {"configurable": {"thread_id": f"eval-{number}"}}
    try:
        result = graph.invoke({"messages": [{"role": "user", "content": question}]}, config)
    except Exception as error:
        print(f"{number}. ERROR: {type(error).__name__}")
        continue
    answer = result["messages"][-1].text
    if expected is None:
        ok = any(phrase in answer.lower() for phrase in REFUSALS)
    else:
        ok = expected in answer.lower()
    finished += 1
    passed += ok
    print(f"{number}. {'PASS' if ok else 'CHECK'} | {question}\n   {answer}\n")
    time.sleep(5)  # go gently on the free-tier rate limit

print(f"Score: {passed}/{finished} answered ({len(TESTS) - finished} errors)")
