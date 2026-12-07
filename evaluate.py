import csv
import sys
from dotenv import load_dotenv
load_dotenv()
from graph import build_graph

QUESTIONS = [
    "What is retrieval-augmented generation and what problems does it solve?",
    "What are the main differences between fine-tuning and RAG?",
    "What is a Random Forest and when does it work well?",
    "How does LangGraph differ from a plain LangChain agent?",
    "What causes class imbalance problems in fraud detection?",
]
PATH = "eval_claims.csv"


def collect():
    rows = []
    for use_critic in (True, False):
        graph = build_graph(use_critic=use_critic)
        mode = "critic" if use_critic else "no_critic"
        for q in QUESTIONS:
            state = graph.invoke({"question": q})
            for n in state["notes"]:
                rows.append({"mode": mode, "question": q, "claim": n["claim"],
                             "url": n["url"], "human_label": ""})
    with open(PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "question", "claim", "url", "human_label"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} claims to {PATH}. Open each URL, then fill human_label with 1 "
          f"(source supports the claim) or 0, and run: python evaluate.py score")


def score():
    stats = {}
    with open(PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["human_label"] in ("0", "1"):
                s = stats.setdefault(r["mode"], [0, 0])
                s[0] += int(r["human_label"])
                s[1] += 1
    for mode, (good, total) in stats.items():
        print(f"{mode}: {good}/{total} claims supported = {good / total:.0%}")


if __name__ == "__main__":
    collect() if sys.argv[1:] == ["collect"] else score()