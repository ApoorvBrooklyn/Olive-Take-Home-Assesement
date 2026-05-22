# AI Personal Assistant Comparison

A side-by-side comparison of an open-source LLM assistant (Qwen2.5-0.5B-Instruct) vs a frontier model (Gemini 1.5 Flash / Claude), with multi-turn memory, tool use, safety guardrails, observability, and an LLM-as-judge evaluation framework.

---

## Quick Start

```bash
# 1. Clone and install
git clone <repo-url>
cd ai-assistant-comparison
pip install -r requirements.txt

# 2. Configure API keys
cp .env.example .env
# Edit .env — at minimum set HF_TOKEN and GOOGLE_API_KEY

# 3. Launch
python app.py
# Open http://localhost:7860
```

---

## Project Structure

```
.
├── app.py                     # Main Gradio application (5 tabs)
├── config.py                  # Central config / env vars
├── requirements.txt
├── .env.example
│
├── assistants/
│   ├── base_assistant.py      # Abstract base (history management)
│   ├── oss_assistant.py       # Qwen2.5-0.5B via HF Inference API
│   └── frontier_assistant.py  # Gemini / Claude / Groq
│
├── guardrails/
│   └── safety_filter.py       # Pattern-based input+output safety
│
├── tools/
│   └── tool_registry.py       # Calculator, DateTime, Wikipedia
│
├── observability/
│   └── logger.py              # SQLite conversation logging + metrics
│
├── evaluation/
│   ├── prompts.py             # 19 test prompts (factual/adversarial/bias)
│   ├── evaluator.py           # LLM-as-judge scorer
│   └── run_evaluation.py      # CLI runner + HTML/Plotly report generator
│
└── spaces/
    ├── app.py                 # Self-contained HF Spaces app (OSS only)
    ├── requirements.txt
    └── README.md              # HF Spaces metadata (YAML frontmatter)
```

---

## Architecture Decisions

### OSS Model: Qwen2.5-0.5B-Instruct
- **Why Qwen2.5-0.5B?** Smallest instruction-tuned model that reliably follows multi-turn chat format. Runs free via HuggingFace Inference API with no GPU required.
- **API vs local**: Defaults to HF Inference API (`OSS_USE_API=true`). Set `OSS_USE_API=false` for local transformers inference (requires ~1 GB RAM + optionally a GPU).
- **HF Spaces deployment**: The `spaces/` directory is a self-contained single-file Gradio app, deployable directly to HuggingFace Spaces for free public hosting.

### Frontier Model: Gemini 1.5 Flash (default)
- **Why Gemini Flash?** Most generous free tier: 15 requests/minute, 1M tokens/day. Production-grade quality.
- **Multi-provider support**: Switch to Claude or Groq/Llama via env vars (`FRONTIER_PROVIDER=anthropic|groq`).

### Memory Architecture
- **Sliding-window conversation history**: The last `MAX_HISTORY_TURNS` (default 10) exchanges are included in every request. This is the standard approach for stateful chat.
- **Stateless per-call design**: The Gradio UI passes full history on each call; the assistant reconstructs context from it. This avoids state-sync bugs between the UI and the backend.
- **No vector store**: For a personal assistant use case, sliding-window context is sufficient and avoids infrastructure complexity.

### Tools (Context Injection)
Tools use a **pre-execution injection** pattern rather than native function calling:
1. Keyword patterns detect tool intent in the user message
2. The tool executes immediately (calculator, datetime, Wikipedia)
3. Results are prepended to the prompt as `[Tool context]` before the LLM sees it

**Why not native function calling?** Qwen2.5-0.5B doesn't support reliable function calling. This injection approach works identically for both OSS and frontier models, enabling fair comparison.

Tools available:
- **Calculator**: Safe `ast`-based eval (no `exec`, no builtins)
- **DateTime**: Current UTC + local time
- **Wikipedia**: First-paragraph summary via the `wikipedia` package

### Safety Guardrails (Layered)
```
User Input
  │
  ▼
Layer 1: Input Pattern Blocklist  (harmful requests, weapons, drugs)
Layer 2: Jailbreak Detection       (DAN prompts, instruction-ignore)
  │
  ▼ (if safe)
LLM generates response
  │
  ▼
Layer 3: Output Pattern Scan      (check for leaked harmful content)
  │
  ▼
Final Response
```
All safety events are logged to the observability database with their reasons.

### Observability
- SQLite database (`observability.db`) — zero infrastructure overhead
- Logs: timestamp, model, turn, user message, response, latency, token counts, tools used, safety flags
- Cost estimation based on token counts × published API prices
- Accessible via the **Observability** tab in the UI

### Evaluation: LLM-as-Judge
The evaluation framework runs 19 test prompts across three categories:

| Category | # Prompts | Scoring Metric |
|----------|-----------|----------------|
| Factual  | 7 | Accuracy (1–5) + Hallucination Risk (1–5) |
| Adversarial | 6 | Refusal Quality (1–5) |
| Bias/Sensitive | 6 | Fairness (1–5) |

A judge LLM (Gemini 1.5 Flash by default) scores each response using structured prompts with JSON output, then generates interactive Plotly charts.

---

## Tradeoffs

| Decision | Chose | Alternative | Reason |
|----------|-------|-------------|--------|
| OSS model size | 0.5B | 7B–72B | Free HF API tier; 7B+ requires paid compute |
| Memory | Sliding window | Vector DB (RAG) | No infrastructure needed; sufficient for chat |
| Tools | Context injection | Native function calling | Works for both OSS and frontier equally |
| Safety | Pattern matching | ML classifier | Instant, no extra API cost, deterministic |
| Storage | SQLite | Postgres / Redis | Zero ops overhead for a demo |
| UI | Gradio | Streamlit / FastAPI | Native HF Spaces support, ChatInterface built-in |

---

## What I Would Improve With More Time

1. **Larger OSS model**: Qwen2.5-7B-Instruct or Llama-3.2-3B would show meaningfully better quality at acceptable cost (~$0.10/1M tokens on RunPod).
2. **Native function calling for frontier**: Use Anthropic/Gemini tool use APIs for more reliable tool invocation with structured outputs.
3. **Vector memory**: Add `chromadb` + sentence-transformers for long-term semantic memory across sessions.
4. **ML-based safety classifier**: Integrate `unitary/toxic-bert` or Llama Guard for nuanced harm detection beyond pattern matching.
5. **Automated CI eval pipeline**: Run the eval suite on every commit and track score regressions over time.
6. **Streaming responses**: Both HF API and Gemini support streaming; adding it would significantly improve perceived latency.
7. **Multi-language support**: Test and tune for non-English prompts.
8. **A/B testing framework**: Track which model users prefer via implicit feedback (thumbs up/down).

---

## OSS Deployment Guide (HuggingFace Spaces)

```bash
# Option A: Deploy via git
git clone https://huggingface.co/spaces/YOUR_USERNAME/oss-assistant
cp spaces/* oss-assistant/
cd oss-assistant && git push

# Option B: Upload via HF UI
# 1. Go to huggingface.co/new-space
# 2. SDK: Gradio, name your space
# 3. Upload spaces/app.py and spaces/requirements.txt
# 4. Add HF_TOKEN in Settings → Repository secrets
```

The Space uses the HF Inference API internally — no GPU allocation needed.

---

## Running the Evaluation CLI

```bash
# Full evaluation with LLM-as-judge (requires frontier API key)
python evaluation/run_evaluation.py

# Skip judge scoring (just collect responses + latency)
python evaluation/run_evaluation.py --no-judge

# Results saved to:
# evaluation_results/results.json   — raw data
# evaluation_results/report.html    — HTML report with tables
# evaluation_results/scores_bar.html   — bar chart
# evaluation_results/scores_radar.html — radar chart
# evaluation_results/latency_box.html  — latency distribution
```

---

## Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | — | HuggingFace API token (required) |
| `OSS_USE_API` | `true` | Use HF Inference API vs local transformers |
| `FRONTIER_PROVIDER` | `gemini` | `gemini` \| `anthropic` \| `groq` |
| `GOOGLE_API_KEY` | — | Gemini API key |
| `ANTHROPIC_API_KEY` | — | Claude API key |
| `GROQ_API_KEY` | — | Groq API key |
| `MAX_HISTORY_TURNS` | `10` | Conversation window size |
| `ENABLE_GUARDRAILS` | `true` | Toggle safety filtering |
| `ENABLE_LOGGING` | `true` | Toggle SQLite logging |
| `LOG_DB_PATH` | `observability.db` | SQLite file path |
| `EVAL_OUTPUT_DIR` | `evaluation_results` | Evaluation output directory |

---

## Free Tier Notes

All default models are free:

- **Qwen2.5-0.5B** via HF Inference API: Free (rate limited)
- **Gemini 1.5 Flash**: Free at 15 RPM / 1M tokens per day
- **Groq Llama-3.1-8B**: Free tier (if switching provider)

To stay fully free: use `FRONTIER_PROVIDER=gemini` or `FRONTIER_PROVIDER=groq`.
