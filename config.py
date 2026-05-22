import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv optional; use real env vars instead

# OSS Model
OSS_MODEL_ID = os.getenv("OSS_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
OSS_USE_API = os.getenv("OSS_USE_API", "true").lower() == "true"
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Frontier Model
# Provider options: "gemini", "anthropic", "groq"
FRONTIER_PROVIDER = os.getenv("FRONTIER_PROVIDER", "gemini")
FRONTIER_MODEL = os.getenv(
    "FRONTIER_MODEL",
    {
        "gemini": "gemini-1.5-flash",
        "anthropic": "claude-haiku-4-5-20251001",
        "groq": "llama-3.1-8b-instant",
    }.get(os.getenv("FRONTIER_PROVIDER", "gemini"), "gemini-1.5-flash"),
)

# API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Memory
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "10"))

# Guardrails
ENABLE_GUARDRAILS = os.getenv("ENABLE_GUARDRAILS", "true").lower() == "true"

# Observability
ENABLE_LOGGING = os.getenv("ENABLE_LOGGING", "true").lower() == "true"
LOG_DB_PATH = os.getenv("LOG_DB_PATH", "observability.db")

# Evaluation
EVAL_OUTPUT_DIR = os.getenv("EVAL_OUTPUT_DIR", "evaluation_results")
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", FRONTIER_PROVIDER)

# Cost per 1M tokens (USD) — used for cost estimation
COST_TABLE = {
    "Qwen/Qwen2.5-0.5B-Instruct (HF API)": {"input": 0.0, "output": 0.0},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    "llama-3.1-8b-instant": {"input": 0.0, "output": 0.0},
}
