---
title: OSS Personal Assistant (Qwen2.5-0.5B)
emoji: 🤖
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Qwen2.5-0.5B personal assistant with memory, tools & guardrails
---

# OSS Personal Assistant — Qwen2.5-0.5B-Instruct

Deployed on HuggingFace Spaces as part of the AI Assistant Comparison project.

## Features
- Multi-turn conversational memory
- Tool use: Calculator, DateTime, Wikipedia lookup
- Safety guardrails (input + output filtering)
- Conversation logging

## Model
`Qwen/Qwen2.5-0.5B-Instruct` via HuggingFace Inference API (no GPU required on the Space).

## Environment Variables
Set in Space Settings → Repository secrets:
- `HF_TOKEN` — your HuggingFace token (for Inference API access)
