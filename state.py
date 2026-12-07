from typing import TypedDict


class State(TypedDict, total=False):
    question: str          # the user's latest message
    standalone: str        # that message rewritten to stand alone
    needs_research: bool
    history: list[dict]    # [{"role": "user" | "assistant", "content": ...}]
    plan: list[str]
    todo: list[str]
    pending: list[dict]
    notes: list[dict]      # verified claims, kept across turns
    round: int
    report: str