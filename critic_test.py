from dotenv import load_dotenv
load_dotenv()
from config import make_llm
from agents import make_critic

TRANSFORMER = ("The transformer is a deep learning architecture based on the multi-head "
               "attention mechanism. It was introduced in the 2017 paper Attention Is All "
               "You Need by researchers at Google.")
RAG = ("Retrieval-augmented generation (RAG) combines a language model with a retrieval step "
       "that fetches relevant documents from an external knowledge base before generating an "
       "answer. This helps reduce hallucinations.")

CASES = [  # (claim, evidence, expected: 1 = supported, 0 = not supported)
    ("Transformers are based on multi-head attention.", TRANSFORMER, 1),
    ("Transformers were introduced in 2017.", TRANSFORMER, 1),
    ("Transformers were invented in 2005.", TRANSFORMER, 0),
    ("Transformers rely on recurrence instead of attention.", TRANSFORMER, 0),
    ("RAG retrieves documents from an external knowledge base before generating an answer.", RAG, 1),
    ("RAG helps reduce hallucinations.", RAG, 1),
    ("RAG requires retraining the language model for every new document.", RAG, 0),
    ("RAG guarantees zero hallucinations.", RAG, 0),
]

critic = make_critic(make_llm())
correct = 0
for claim, evidence, expected in CASES:
    state = {"pending": [{"claim": claim, "evidence": evidence,
                          "sub_question": "q", "url": "u", "title": "t"}],
             "notes": [], "plan": ["q"], "round": 0}
    approved = len(critic(state)["notes"]) == 1
    ok = approved == bool(expected)
    correct += ok
    print("OK  " if ok else "FAIL", "approved" if approved else "rejected", "|", claim)

print(f"\n{correct}/{len(CASES)} correct")