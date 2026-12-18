import os
import tempfile
import gradio as gr
from router import answer

CSS = """
.gradio-container {max-width: 960px !important; margin: auto;}
#hero {text-align: center; padding: 12px 0 6px;}
#hero h1 {font-size: 2.2rem; margin-bottom: 4px;}
#hero p {opacity: .75; margin-top: 0; font-size: 1rem;}
.mode-badge {display: inline-block; padding: 5px 16px; border-radius: 20px;
             font-size: .88rem; font-weight: 600; margin-bottom: 10px;}
.mode-rag  {background: rgba(99,102,241,.18); color: #818cf8;
            border: 1px solid #6366f1;}
.mode-crew {background: rgba(34,197,94,.15); color: #4ade80;
            border: 1px solid #22c55e;}
#foot {text-align: center; opacity: .6; font-size: .82rem; margin-top: 14px;}
"""

EXAMPLES = [
    "What are the main differences between fine-tuning and RAG?",
    "How does the transformer self-attention mechanism work?",
    "What are the best practices for building AI agents in 2026?",
    "Explain reinforcement learning from human feedback (RLHF).",
]


def run(question, pdf_file, api_key):
    question = (question or "").strip()
    api_key = (api_key or "").strip()

    if not question:
        return "Please enter a research question.", ""
    if not api_key:
        return (
            "Please enter your Gemini API key. "
            "Get a free one at https://aistudio.google.com/apikey",
            "",
        )

    pdf_path = None
    tmp = None
    try:
        if pdf_file is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            src = pdf_file if isinstance(pdf_file, str) else pdf_file.name
            with open(src, "rb") as f:
                tmp.write(f.read())
            tmp.close()
            pdf_path = tmp.name

        text, mode = answer(question, pdf_path, api_key)
        badge_class = "mode-rag" if pdf_path else "mode-crew"
        badge = f'<span class="mode-badge {badge_class}">{mode}</span>'
        return text, badge

    except Exception as e:
        return f"Something went wrong:\n\n{e}\n\nCheck your API keys and try again.", ""
    finally:
        if tmp and os.path.exists(tmp.name):
            os.unlink(tmp.name)


with gr.Blocks(title="ResearchMind") as demo:
    gr.HTML(
        '<div id="hero">'
        "<h1>🧠 ResearchMind</h1>"
        "<p>Upload a PDF to research it with Agentic RAG, "
        "or ask anything for multi-agent web research with CrewAI.</p>"
        "</div>"
    )

    with gr.Row():
        with gr.Column(scale=3):
            question = gr.Textbox(
                label="Research question",
                lines=3,
                placeholder="e.g. What does this paper say about attention? "
                            "Or ask anything without a PDF.",
            )
        with gr.Column(scale=2):
            api_key = gr.Textbox(
                label="Your Gemini API key",
                type="password",
                placeholder="Used for this request only, never stored",
            )
            pdf_file = gr.File(
                label="Upload a PDF (optional)",
                file_types=[".pdf"],
            )
            run_btn = gr.Button("Research", variant="primary", size="lg")

    gr.Examples(
        examples=[[e] for e in EXAMPLES],
        inputs=[question],
        label="Try an example (no PDF needed)",
    )

    mode_badge = gr.HTML("")
    answer_out = gr.Markdown(value="Your answer will appear here.")

    gr.HTML(
        '<div id="foot">'
        "With a PDF → Agentic RAG (document first, web fallback). "
        "Without a PDF → CrewAI multi-agent web research. "
        "Your API key is used only for the current request and never stored."
        "</div>"
    )

    run_btn.click(run, [question, pdf_file, api_key], [answer_out, mode_badge])
    question.submit(run, [question, pdf_file, api_key], [answer_out, mode_badge])


if __name__ == "__main__":
    # No arguments needed for HuggingFace Spaces.
    # For local: http://127.0.0.1:7860
    demo.launch()