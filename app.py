import os
import html
import uuid
import gradio as gr
from config import MAX_ROUNDS
from graph import build_graph, MEMORY

STEPS = [
    ("router", "🧩", "Router", "Decides whether new research is needed"),
    ("planner", "🧭", "Planner", "Splits the question into sub-questions"),
    ("researcher", "🔎", "Researcher", "Searches the web and extracts claims"),
    ("critic", "⚖️", "Critic", "Keeps only claims the sources support"),
    ("writer", "✍️", "Writer", "Writes the cited answer"),
]

EXAMPLES = [
    "What are the main differences between fine-tuning and RAG?",
    "How does LangGraph differ from a plain LangChain agent?",
    "What causes class imbalance problems in fraud detection?",
]

CSS = """
.gradio-container {max-width: 1100px !important; margin: auto;}
#hero {text-align: center; padding: 8px 0 4px;}
#hero h1 {font-size: 2rem; margin-bottom: 4px;}
#hero p {opacity: .75; margin-top: 0;}
.pipeline {display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin: 8px 0;}
.step {border: 1px solid rgba(128,128,128,.35); border-radius: 12px; padding: 12px 8px;
       text-align: center; opacity: .55; transition: all .3s;}
.step .icon {font-size: 1.4rem;}
.step .name {font-weight: 600; margin-top: 4px;}
.step .desc {font-size: .74rem; opacity: .8; margin-top: 4px; min-height: 2.2em;}
.step.active {opacity: 1; border-color: #6366f1; box-shadow: 0 0 0 2px rgba(99,102,241,.25);
              animation: pulse 1.4s infinite;}
.step.done {opacity: 1; border-color: #22c55e; background: rgba(34,197,94,.08);}
.step.skip {opacity: .8; border-style: dashed; border-color: #94a3b8;}
@keyframes pulse {50% {box-shadow: 0 0 0 6px rgba(99,102,241,.12);}}
@media (max-width: 700px) {.pipeline {grid-template-columns: repeat(2, 1fr);}}
#foot {text-align: center; opacity: .6; font-size: .85rem; margin-top: 12px;}
"""


def pipeline_html(status, detail):
    cards = []
    for key, icon, name, desc in STEPS:
        state = status.get(key, "idle")
        text = html.escape(detail.get(key, desc))
        cards.append(f'<div class="step {state}"><div class="icon">{icon}</div>'
                     f'<div class="name">{name}</div><div class="desc">{text}</div></div>')
    return f'<div class="pipeline">{"".join(cards)}</div>'


def respond(message, chat, api_key, thread_id):
    chat = list(chat or [])
    message = (message or "").strip()
    if not message:
        yield chat, pipeline_html({}, {}), gr.skip(), gr.skip()
        return

    chat.append({"role": "user", "content": message})
    if not (api_key or "").strip():
        chat.append({"role": "assistant", "content":
                     "Please paste your free Gemini API key first "
                     "(get one at https://aistudio.google.com/apikey)."})
        yield chat, pipeline_html({}, {}), message, gr.skip()
        return

    status = {k: "idle" for k, *_ in STEPS}
    detail, claims = {}, gr.skip()
    chat.append({"role": "assistant", "content": "⏳ Working on it..."})
    status["router"] = "active"

    def out():
        return chat, pipeline_html(status, detail), "", claims

    yield out()
    config = {"configurable": {"thread_id": thread_id}}
    try:
        graph = build_graph(api_key.strip(), checkpointer=MEMORY)
        for update in graph.stream({"question": message}, config, stream_mode="updates"):
            for node, o in update.items():
                if node == "decide":
                    status["router"] = "done"
                    if o["needs_research"]:
                        detail["router"] = "New research needed"
                        status["planner"] = "active"
                    else:
                        detail["router"] = "Answering from earlier findings"
                        for k in ("planner", "researcher", "critic"):
                            status[k] = "skip"
                            detail[k] = "Reused earlier findings"
                        status["writer"] = "active"
                elif node == "planner":
                    status["planner"], status["researcher"] = "done", "active"
                    detail["planner"] = f"{len(o['plan'])} sub-questions"
                elif node == "researcher":
                    status["researcher"], status["critic"] = "done", "active"
                    detail["researcher"] = f"{len(o['pending'])} candidate claims"
                elif node == "critic":
                    status["critic"] = "done"
                    claims = [[n["claim"], n["url"]] for n in o["notes"]]
                    detail["critic"] = f"{len(claims)} verified in total (round {o['round']})"
                    if o["todo"] and o["round"] < MAX_ROUNDS:
                        status["researcher"] = "active"
                        detail["researcher"] = f"Retrying {len(o['todo'])} uncovered sub-questions"
                    else:
                        status["writer"] = "active"
                elif node == "writer":
                    status["writer"] = "done"
                    detail["writer"] = "Answer ready"
                    chat[-1]["content"] = o["report"]
                yield out()
    except Exception:
        for k, v in status.items():
            if v == "active":
                status[k] = "idle"
        chat[-1]["content"] = "Something went wrong. Check your API keys and quota, then try again."
        yield out()


def new_chat():
    return [], str(uuid.uuid4()), pipeline_html({}, {}), [], ""


with gr.Blocks(title="Research Team") as demo:
    thread_id = gr.State("")
    gr.HTML('<div id="hero"><h1>🧠 Research Team</h1>'
            '<p>Chat with four AI agents that research your questions and only cite claims '
            'their sources support. Ask follow-ups any time.</p></div>')

    api_key = gr.Textbox(label="Your Gemini API key", type="password",
                         placeholder="Used for each request only, never stored")
    pipeline = gr.HTML(pipeline_html({}, {}))
    chatbot = gr.Chatbot(height=460, label="Conversation")
    with gr.Row():
        msg = gr.Textbox(show_label=False, scale=5, lines=1,
                         placeholder="Ask a research question, then follow up...")
        send = gr.Button("Send", variant="primary", scale=1)
        clear = gr.Button("New chat", scale=1)
    gr.Examples(examples=[[e] for e in EXAMPLES], inputs=[msg], label="Try an example")

    with gr.Accordion("Verified claims so far", open=False):
        claims_out = gr.Dataframe(headers=["Verified claim", "Source"],
                                  datatype=["str", "str"], wrap=True, interactive=False)

    gr.HTML('<div id="foot">Educational demo. Verify important facts yourself. '
            'Conversations are kept in server memory only and are lost on restart.</div>')

    io = [msg, chatbot, api_key, thread_id]
    outs = [chatbot, pipeline, msg, claims_out]
    send.click(respond, io, outs)
    msg.submit(respond, io, outs)
    clear.click(new_chat, None, [chatbot, thread_id, pipeline, claims_out, msg])
    demo.load(lambda: str(uuid.uuid4()), None, thread_id)

if __name__ == "__main__":
    on_render = "PORT" in os.environ
    demo.launch(
        server_name="0.0.0.0" if on_render else "127.0.0.1",
        server_port=int(os.environ.get("PORT", 7860)),
        theme=gr.themes.Soft(primary_hue="indigo"),
        css=CSS,
    )