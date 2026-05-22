"""
Lightweight tool registry with keyword-based dispatch.
Tools are injected into the user message as context before LLM inference,
making them work identically for both OSS and frontier models.
"""
import re
import ast
import math
import operator
from datetime import datetime, timezone
from typing import Optional


# ------------------------------------------------------------------ #
# Tool implementations                                                  #
# ------------------------------------------------------------------ #

def _safe_eval(expr: str) -> str:
    """Evaluate a mathematical expression safely (no builtins, no exec)."""
    # Translate ^ to ** so users can write 2^10 for power
    expr = expr.replace("^", "**")
    allowed_names = {
        k: v for k, v in math.__dict__.items() if not k.startswith("_")
    }
    allowed_names.update({"abs": abs, "round": round})
    try:
        tree = ast.parse(expr, mode="eval")
        # Whitelist node types
        _SAFE_NODES = (
            ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call,
            ast.Constant, ast.Name,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
            ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd,
        )
        for node in ast.walk(tree):
            if not isinstance(node, _SAFE_NODES):
                return f"Error: unsupported expression element '{type(node).__name__}'"
        result = eval(compile(tree, "<string>", "eval"), {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def run_calculator(expr: str) -> str:
    result = _safe_eval(expr.strip())
    return f"Calculator result: {expr} = {result}"


def run_datetime() -> str:
    now = datetime.now(timezone.utc)
    local = datetime.now()
    return (
        f"Current UTC time: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
        f"Current local time: {local.strftime('%Y-%m-%d %H:%M:%S')}"
    )


def run_wikipedia(query: str) -> str:
    try:
        import wikipedia
        wikipedia.set_lang("en")
        summary = wikipedia.summary(query, sentences=3, auto_suggest=True)
        return f"Wikipedia summary for '{query}':\n{summary}"
    except Exception as e:
        return f"Wikipedia lookup failed for '{query}': {e}"


# ------------------------------------------------------------------ #
# Dispatch logic                                                        #
# ------------------------------------------------------------------ #

_CALC_PATTERN = re.compile(
    r"(?:calculate|compute|what is|evaluate|solve)\s+(.+?)(?:\?|$)|"
    r"(\d[\d\s\+\-\*\/\(\)\.\^%]+\d)\s*=?\s*\?",
    re.IGNORECASE,
)
_DATE_PATTERN = re.compile(
    r"(?:what(?:'s| is| time)(?:\s+(?:the|is|it))?\s*(?:the\s+)?(?:current\s+)?(?:date|time|day))|"
    r"(?:current (?:date|time|day))|"
    r"(?:what time is it)|"
    r"(?:today'?s? (?:date|day))",
    re.IGNORECASE,
)
_WIKI_PATTERN = re.compile(
    r"(?:who (?:is|was)|what (?:is|was) (?:the )?(?:history of|definition of)?|"
    r"tell me about|explain|biography of)\s+(.+?)(?:\?|$)",
    re.IGNORECASE,
)


class ToolRegistry:
    """
    Detects tool intents in a user message, runs the tool,
    and returns an augmented message with injected context.
    """

    def augment(self, user_message: str) -> tuple[str, list[str]]:
        """
        Returns (augmented_message, list_of_tools_used).
        Augmented message has tool results prepended as context.
        """
        tools_used: list[str] = []
        injections: list[str] = []

        # DateTime
        if _DATE_PATTERN.search(user_message):
            result = run_datetime()
            injections.append(f"[Tool: DateTime]\n{result}")
            tools_used.append("datetime")

        # Calculator
        calc_match = _CALC_PATTERN.search(user_message)
        if calc_match:
            expr = (calc_match.group(1) or calc_match.group(2) or "").strip()
            # Only if it looks like a numeric expression
            if expr and re.search(r"\d", expr):
                result = run_calculator(expr)
                injections.append(f"[Tool: Calculator]\n{result}")
                tools_used.append("calculator")

        # Wikipedia (only if no other tool matched, to avoid noise)
        if not tools_used:
            wiki_match = _WIKI_PATTERN.search(user_message)
            if wiki_match:
                query = wiki_match.group(1).strip()
                if len(query) > 3:
                    result = run_wikipedia(query)
                    injections.append(f"[Tool: Wikipedia]\n{result}")
                    tools_used.append("wikipedia")

        if injections:
            context_block = "\n\n".join(injections)
            augmented = (
                f"[Context from tools — use this to answer accurately]\n"
                f"{context_block}\n\n"
                f"User question: {user_message}"
            )
            return augmented, tools_used

        return user_message, tools_used
