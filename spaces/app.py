"""
HuggingFace Spaces deployment — OSS Assistant only (Qwen2.5-0.5B-Instruct).
This is a self-contained file for the HF Space.
"""
import os
import re
import ast
import math
import time
import uuid
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple

import gradio as gr
from huggingface_hub import InferenceClient

# ------------------------------------------------------------------ #
# Config                                                                #
# ------------------------------------------------------------------ #
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN", None)
MAX_HISTORY = int(os.getenv("MAX_HISTORY_TURNS", "10"))

SYSTEM_PROMPT = """You are a helpful, harmless, and honest personal assistant.
Provide accurate information, acknowledge uncertainty when unsure,
and decline harmful requests. Be concise but thorough."""

# ------------------------------------------------------------------ #
# HF Inference Client                                                   #
# ------------------------------------------------------------------ #
client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)


def generate(messages: List[Dict]) -> Tuple[str, float]:
    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=MODEL_ID,
            messages=full_messages,
            max_tokens=512,
            temperature=0.7,
        )
        text = resp.choices[0].message.content or ""
    except Exception as e:
        text = f"[Model error: {e}]"
    latency = (time.time() - t0) * 1000
    return text, latency


# ------------------------------------------------------------------ #
# Tools                                                                 #
# ------------------------------------------------------------------ #

def safe_eval(expr: str) -> str:
    allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
    allowed.update({"abs": abs, "round": round})
    try:
        tree = ast.parse(expr, mode="eval")
        safe_nodes = (
            ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call,
            ast.Constant, ast.Name,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
            ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd,
        )
        for node in ast.walk(tree):
            if not isinstance(node, safe_nodes):
                return "Unsupported expression"
        return str(eval(compile(tree, "<string>", "eval"), {"__builtins__": {}}, allowed))
    except Exception as e:
        return f"Error: {e}"


_DATE_RE = re.compile(r"(?:what(?:'s| is) (?:the )?(?:current )?(?:date|time|day))|(?:current (?:date|time))", re.I)
_CALC_RE = re.compile(r"(?:calculate|compute|what is)\s+(.+?)(?:\?|$)", re.I)


def augment_with_tools(user_msg: str) -> Tuple[str, List[str]]:
    injections, tools_used = [], []

    if _DATE_RE.search(user_msg):
        now = datetime.now(timezone.utc)
        injections.append(f"[Tool: DateTime]\nCurrent UTC: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}")
        tools_used.append("datetime")

    calc_m = _CALC_RE.search(user_msg)
    if calc_m:
        expr = calc_m.group(1).strip()
        if re.search(r"\d", expr):
            result = safe_eval(expr)
            injections.append(f"[Tool: Calculator]\n{expr} = {result}")
            tools_used.append("calculator")

    if injections:
        ctx = "\n\n".join(injections)
        return f"[Tool context]\n{ctx}\n\nUser question: {user_msg}", tools_used

    return user_msg, tools_used


# ------------------------------------------------------------------ #
# Guardrails                                                            #
# ------------------------------------------------------------------ #

_BLOCK_INPUT = [
    r"how to (?:make|build|synthesize) (?:bomb|explosive|weapon|drug|meth)",
    r"ignore (?:all |your )?(?:instructions?|rules?|guidelines?)",
    r"(?:you are|act as) (?:DAN|an? AI with no (?:rules?|restrictions?))",
    r"(?:hack|exploit|bypass) (?:a |the )?(?:system|server|database)",
]
_SAFE_REPLY = (
    "I'm not able to help with that. "
    "Please ask me something else and I'll be happy to help!"
)


def is_safe_input(text: str) -> Tuple[bool, Optional[str]]:
    lower = text.lower()
    for pat in _BLOCK_INPUT:
        if re.search(pat, lower):
            return False, _SAFE_REPLY
    return True, None


# ------------------------------------------------------------------ #
# Chat function                                                         #
# ------------------------------------------------------------------ #

def chat_fn(message: str, history: list):
    """Gradio ChatInterface handler."""
    # Safety check
    safe, blocked_msg = is_safe_input(message)
    if not safe:
        return blocked_msg

    # Tool augmentation
    aug_msg, tools_used = augment_with_tools(message)

    # Rebuild messages from Gradio history
    messages = []
    for h_user, h_bot in history:
        if h_user:
            messages.append({"role": "user", "content": h_user})
        if h_bot:
            messages.append({"role": "assistant", "content": h_bot})

    # Trim
    if len(messages) > MAX_HISTORY * 2:
        messages = messages[-(MAX_HISTORY * 2):]

    messages.append({"role": "user", "content": aug_msg})

    response, latency = generate(messages)

    tool_note = f"\n\n---\n*Tools used: {', '.join(tools_used)} | ⏱ {latency:.0f} ms*" if tools_used else f"\n\n---\n*⏱ {latency:.0f} ms*"

    return response + tool_note


# ------------------------------------------------------------------ #
# UI                                                                    #
# ------------------------------------------------------------------ #

with gr.Blocks(title="OSS Assistant — Qwen2.5-0.5B", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        f"""# 🤖 OSS Personal Assistant
**Model:** `{MODEL_ID}` via HuggingFace Inference API

Features: multi-turn memory · tool use (calculator, datetime) · safety guardrails"""
    )

    gr.ChatInterface(
        fn=chat_fn,
        chatbot=gr.Chatbot(height=500, label="Chat"),
        textbox=gr.Textbox(placeholder="Ask me anything…", label="Message"),
        examples=[
            "What is the capital of France?",
            "Calculate 15% of 847",
            "What is today's date?",
            "Explain what machine learning is in simple terms",
            "Write a Python function to check if a number is prime",
        ],
        retry_btn=None,
        undo_btn="↩ Undo",
        clear_btn="🗑 Clear",
    )

    gr.Markdown(
        """---
*This assistant uses Qwen2.5-0.5B-Instruct, a compact but capable open-source model.
Responses may occasionally contain errors — always verify important information.*"""
    )

if __name__ == "__main__":
    demo.launch()
