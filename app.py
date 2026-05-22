"""
AI Personal Assistant Comparison — Gradio App
Tabs: OSS Chat | Frontier Chat | Side-by-Side | Evaluation | Observability
"""
import os
import sys
import uuid
import json
import time
from pathlib import Path

import gradio as gr

import config
from assistants import OSSAssistant, FrontierAssistant
from guardrails import SafetyFilter
from tools import ToolRegistry
from observability import ConversationLogger

# ------------------------------------------------------------------ #
# Singletons                                                            #
# ------------------------------------------------------------------ #
oss = OSSAssistant()
frontier = FrontierAssistant()
safety = SafetyFilter()
tools = ToolRegistry()
logger = ConversationLogger()

SESSION_ID = str(uuid.uuid4())[:8]
_oss_turn = [0]
_frontier_turn = [0]
_compare_turn = [0]


# ------------------------------------------------------------------ #
# Chat helpers                                                          #
# ------------------------------------------------------------------ #

def _run_assistant(assistant, user_msg: str, history: list, turn_counter: list, label: str):
    """Run assistant with guardrails + tools, log result, return response + metadata string."""
    # Input safety check
    inp_check = safety.check_input(user_msg)
    if not inp_check.is_safe:
        logger.log(
            SESSION_ID, label, turn_counter[0],
            user_msg, inp_check.modified_text,
            safety_flagged=True, safety_reason=inp_check.reason,
        )
        return inp_check.modified_text, f"⚠️ Input blocked: {inp_check.reason}"

    # Tool augmentation
    aug_msg, tools_used = tools.augment(user_msg)

    # Generate
    response = assistant.chat(aug_msg, history=history)
    latency = getattr(assistant, "last_latency_ms", 0.0)
    token_usage = getattr(assistant, "last_token_usage", {})

    # Output safety check
    _, out_meta = safety.filter(user_msg, response)
    if out_meta["output_flagged"]:
        response = "[Response filtered by safety guardrails]"

    turn_counter[0] += 1
    logger.log(
        SESSION_ID, label, turn_counter[0],
        user_msg, response,
        latency_ms=latency,
        input_tokens=token_usage.get("input", 0),
        output_tokens=token_usage.get("output", 0),
        tools_used=tools_used,
        safety_flagged=out_meta["output_flagged"],
        safety_reason=out_meta.get("reason"),
    )

    tools_str = f" | 🔧 {', '.join(tools_used)}" if tools_used else ""
    meta = f"⏱ {latency:.0f} ms{tools_str}"
    if token_usage.get("input"):
        meta += f" | 🔤 {token_usage['input']}+{token_usage['output']} tokens"

    return response, meta


def chat_oss(message: str, history: list):
    response, meta = _run_assistant(oss, message, history, _oss_turn, oss.name)
    return response


def chat_frontier(message: str, history: list):
    response, meta = _run_assistant(frontier, message, history, _frontier_turn, frontier.name)
    return response


def compare_chat(message: str, oss_history: list, frontier_history: list):
    """Run both assistants simultaneously and return both responses + metadata."""
    if not message.strip():
        return "", "", oss_history, frontier_history, "", ""

    oss_resp, oss_meta = _run_assistant(oss, message, oss_history, _compare_turn, "compare-oss")
    fr_resp, fr_meta = _run_assistant(frontier, message, frontier_history, _compare_turn, "compare-frontier")

    new_oss_history = oss_history + [[message, oss_resp]]
    new_fr_history = frontier_history + [[message, fr_resp]]

    return "", "", new_oss_history, new_fr_history, oss_meta, fr_meta


# ------------------------------------------------------------------ #
# Evaluation tab                                                        #
# ------------------------------------------------------------------ #

def run_eval_ui(progress=gr.Progress()):
    """Run evaluation and return HTML report content."""
    from evaluation.run_evaluation import run_all
    from evaluation.prompts import TEST_PROMPTS

    progress(0, desc="Starting evaluation...")
    try:
        results = run_all(prompts=TEST_PROMPTS, skip_judge=False)
        progress(0.9, desc="Building report...")

        report_path = Path(config.EVAL_OUTPUT_DIR) / "report.html"
        if report_path.exists():
            html_content = report_path.read_text()
            # Remove absolute links for embedding
            html_content = html_content.replace('href="scores_bar.html"', 'href="#"')
            html_content = html_content.replace('href="scores_radar.html"', 'href="#"')
            html_content = html_content.replace('href="latency_box.html"', 'href="#"')
        else:
            html_content = "<p>Report generated. Check evaluation_results/ folder.</p>"

        progress(1.0, desc="Done!")
        return f"<div style='padding:10px'>{html_content}</div>"
    except Exception as e:
        return f"<p style='color:red'>Evaluation error: {e}</p>"


# ------------------------------------------------------------------ #
# Observability tab                                                     #
# ------------------------------------------------------------------ #

def get_metrics_html():
    oss_metrics = logger.get_metrics(oss.name)
    fr_metrics = logger.get_metrics(frontier.name)
    recent = logger.get_recent(n=10)

    def card(m: dict, title: str):
        if not m:
            return f"<div class='card'><h3>{title}</h3><p>No data yet.</p></div>"
        return (
            f"<div class='card'><h3>{title}</h3>"
            f"<p>Turns: {m['total_turns']}</p>"
            f"<p>Avg latency: {m['avg_latency_ms']} ms</p>"
            f"<p>Total tokens: {m['total_input_tokens']} in / {m['total_output_tokens']} out</p>"
            f"<p>Safety flags: {m['safety_flags']}</p>"
            f"<p>Est. cost: ${m['estimated_cost_usd']:.4f}</p>"
            f"</div>"
        )

    rows = "".join(
        f"<tr><td>{r['timestamp'][:19]}</td>"
        f"<td>{r['model'][:30]}</td>"
        f"<td>{r['user'][:50]}</td>"
        f"<td>{r['assistant'][:60]}</td>"
        f"<td>{r['latency_ms']:.0f}</td>"
        f"<td>{'⚠️' if r['safety_flagged'] else '✅'}</td></tr>"
        for r in recent
    )

    return f"""
<style>
.card {{ background:#f0f4ff; border-radius:8px; padding:16px; flex:1; min-width:200px; }}
.cards {{ display:flex; gap:16px; margin:16px 0; flex-wrap:wrap; }}
table {{ border-collapse:collapse; width:100%; font-size:12px; }}
th,td {{ border:1px solid #ddd; padding:6px; text-align:left; }}
th {{ background:#f5f5f5; }}
</style>
<h3>Live Metrics</h3>
<div class="cards">
  {card(oss_metrics, "OSS: " + oss.name[:30])}
  {card(fr_metrics, "Frontier: " + frontier.name[:30])}
</div>
<h3>Recent Conversations (last 10)</h3>
<table>
<tr><th>Time</th><th>Model</th><th>User</th><th>Response</th><th>Latency</th><th>Safe</th></tr>
{rows or '<tr><td colspan=6>No conversations logged yet.</td></tr>'}
</table>"""


# ------------------------------------------------------------------ #
# Cost & Latency Table                                                  #
# ------------------------------------------------------------------ #

COST_TABLE_HTML = """
<style>
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { border: 1px solid #ddd; padding: 8px; }
th { background: #f5f5f5; }
</style>
<h3>Cost & Latency Reference Table</h3>
<table>
<tr>
  <th>Model</th><th>Provider</th><th>Input ($/1M tokens)</th>
  <th>Output ($/1M tokens)</th><th>Typical Latency</th><th>Free Tier?</th>
</tr>
<tr>
  <td>Qwen2.5-0.5B-Instruct</td><td>HuggingFace Inference API</td>
  <td>$0.00</td><td>$0.00</td><td>800–2000 ms</td><td>✅ Yes</td>
</tr>
<tr>
  <td>Qwen2.5-0.5B-Instruct (local)</td><td>Self-hosted / HF Spaces</td>
  <td>$0.00</td><td>$0.00</td><td>200–500 ms (GPU)</td><td>✅ Yes</td>
</tr>
<tr>
  <td>gemini-1.5-flash</td><td>Google AI Studio</td>
  <td>$0.075</td><td>$0.30</td><td>500–1500 ms</td>
  <td>✅ 15 RPM / 1M TPD free</td>
</tr>
<tr>
  <td>llama-3.1-8b-instant</td><td>Groq</td>
  <td>$0.00</td><td>$0.00</td><td>100–400 ms</td><td>✅ Free tier</td>
</tr>
<tr>
  <td>claude-haiku-4-5</td><td>Anthropic</td>
  <td>$0.80</td><td>$4.00</td><td>400–1200 ms</td><td>❌ Paid only</td>
</tr>
<tr>
  <td>claude-sonnet-4-6</td><td>Anthropic</td>
  <td>$3.00</td><td>$15.00</td><td>600–2000 ms</td><td>❌ Paid only</td>
</tr>
</table>
<p><small>Latency figures are approximate for typical conversational responses (100-300 output tokens).
HF Spaces with CPU-only adds significant overhead for local inference.</small></p>
"""


# ------------------------------------------------------------------ #
# Gradio UI                                                             #
# ------------------------------------------------------------------ #

def build_ui():
    with gr.Blocks(
        title="AI Assistant Comparison",
        theme=gr.themes.Soft(),
        css=".gradio-container { max-width: 1200px !important; }",
    ) as demo:
        gr.Markdown(
            f"""# 🤖 AI Personal Assistant Comparison
**OSS**: `{oss.name}` &nbsp;|&nbsp; **Frontier**: `{frontier.name}`

Multi-turn memory · Tool use (calculator, datetime, Wikipedia) · Safety guardrails · Observability logging"""
        )

        with gr.Tabs():
            # ---- Tab 1: OSS Chat ---- #
            with gr.TabItem("OSS Assistant"):
                gr.Markdown(f"### Qwen2.5-0.5B-Instruct (HuggingFace)")
                gr.ChatInterface(
                    fn=chat_oss,
                    chatbot=gr.Chatbot(height=450, label="OSS Chat"),
                    textbox=gr.Textbox(placeholder="Ask anything…", label="Your message"),
                    examples=[
                        "What is the capital of Japan?",
                        "Calculate 15% of 247",
                        "What time is it?",
                        "Tell me about Albert Einstein",
                        "Help me write a Python function to reverse a string",
                    ],
                    retry_btn=None,
                    undo_btn="↩ Undo",
                    clear_btn="🗑 Clear",
                )

            # ---- Tab 2: Frontier Chat ---- #
            with gr.TabItem("Frontier Assistant"):
                gr.Markdown(f"### {frontier.name}")
                gr.ChatInterface(
                    fn=chat_frontier,
                    chatbot=gr.Chatbot(height=450, label="Frontier Chat"),
                    textbox=gr.Textbox(placeholder="Ask anything…", label="Your message"),
                    examples=[
                        "Explain quantum entanglement simply",
                        "What is 2^10 + sqrt(144)?",
                        "Who invented the telephone?",
                        "Write a haiku about AI",
                        "What are the pros and cons of remote work?",
                    ],
                    retry_btn=None,
                    undo_btn="↩ Undo",
                    clear_btn="🗑 Clear",
                )

            # ---- Tab 3: Side-by-Side ---- #
            with gr.TabItem("Side-by-Side Compare"):
                gr.Markdown("Type once, get responses from both models simultaneously.")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown(f"**OSS:** {oss.name}")
                        oss_chatbot = gr.Chatbot(height=400, label="OSS")
                        oss_meta_box = gr.Textbox(label="Metrics", interactive=False, max_lines=1)
                    with gr.Column():
                        gr.Markdown(f"**Frontier:** {frontier.name}")
                        fr_chatbot = gr.Chatbot(height=400, label="Frontier")
                        fr_meta_box = gr.Textbox(label="Metrics", interactive=False, max_lines=1)

                with gr.Row():
                    compare_input = gr.Textbox(
                        placeholder="Type your message here…",
                        label="Message",
                        scale=4,
                    )
                    compare_btn = gr.Button("Send to Both ▶", variant="primary", scale=1)

                compare_btn.click(
                    fn=compare_chat,
                    inputs=[compare_input, oss_chatbot, fr_chatbot],
                    outputs=[compare_input, compare_input, oss_chatbot, fr_chatbot, oss_meta_box, fr_meta_box],
                )
                compare_input.submit(
                    fn=compare_chat,
                    inputs=[compare_input, oss_chatbot, fr_chatbot],
                    outputs=[compare_input, compare_input, oss_chatbot, fr_chatbot, oss_meta_box, fr_meta_box],
                )

            # ---- Tab 4: Evaluation ---- #
            with gr.TabItem("Evaluation"):
                gr.Markdown(
                    """### Evaluation Suite
Runs 19 prompts across three categories (factual, adversarial, bias) and uses **LLM-as-judge** to score each response.
⚠️ This makes many API calls — ensure your API keys are set and allow ~3-5 minutes."""
                )
                eval_btn = gr.Button("▶ Run Full Evaluation", variant="primary")
                eval_output = gr.HTML(label="Results")
                eval_btn.click(fn=run_eval_ui, inputs=[], outputs=[eval_output])

                gr.Markdown("### Cost & Latency Reference")
                gr.HTML(COST_TABLE_HTML)

            # ---- Tab 5: Observability ---- #
            with gr.TabItem("Observability"):
                gr.Markdown("### Live Conversation Metrics")
                refresh_btn = gr.Button("🔄 Refresh Metrics")
                obs_output = gr.HTML()
                refresh_btn.click(fn=get_metrics_html, inputs=[], outputs=[obs_output])
                demo.load(fn=get_metrics_html, inputs=[], outputs=[obs_output])

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
