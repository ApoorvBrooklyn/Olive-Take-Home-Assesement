import time
import sys
import os
from typing import List, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from assistants.base_assistant import BaseAssistant, SYSTEM_PROMPT


class FrontierAssistant(BaseAssistant):
    """
    Frontier model assistant. Supports Gemini (default/free), Anthropic Claude, and Groq.
    Configure via FRONTIER_PROVIDER env var: 'gemini' | 'anthropic' | 'groq'
    """

    def __init__(
        self,
        provider: str = config.FRONTIER_PROVIDER,
        model: str = config.FRONTIER_MODEL,
    ):
        super().__init__(name=f"{model} ({provider})")
        self.provider = provider
        self.model = model
        self._client = None
        self._last_latency_ms: float = 0.0
        self._last_input_tokens: int = 0
        self._last_output_tokens: int = 0

    # ------------------------------------------------------------------ #
    # Lazy-init clients                                                     #
    # ------------------------------------------------------------------ #
    def _gemini_client(self):
        if self._client is None:
            import google.generativeai as genai
            genai.configure(api_key=config.GOOGLE_API_KEY)
            self._client = genai.GenerativeModel(
                self.model,
                system_instruction=self.system_prompt,
            )
        return self._client

    def _anthropic_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        return self._client

    def _groq_client(self):
        if self._client is None:
            from groq import Groq
            self._client = Groq(api_key=config.GROQ_API_KEY)
        return self._client

    # ------------------------------------------------------------------ #
    # Generation                                                            #
    # ------------------------------------------------------------------ #
    def _generate(self, messages: List[Dict[str, str]]) -> str:
        t0 = time.time()
        try:
            if self.provider == "gemini":
                text = self._generate_gemini(messages)
            elif self.provider == "anthropic":
                text = self._generate_anthropic(messages)
            elif self.provider == "groq":
                text = self._generate_groq(messages)
            else:
                text = f"[Unknown provider: {self.provider}]"
        except Exception as e:
            text = f"[Frontier model error: {e}]"
        self._last_latency_ms = (time.time() - t0) * 1000
        return text

    def _generate_gemini(self, messages: List[Dict[str, str]]) -> str:
        client = self._gemini_client()
        # Convert to Gemini history format
        history = []
        for m in messages[:-1]:
            role = "user" if m["role"] == "user" else "model"
            history.append({"role": role, "parts": [m["content"]]})
        chat = client.start_chat(history=history)
        resp = chat.send_message(messages[-1]["content"])
        # Token counts (Gemini returns them)
        usage = getattr(resp, "usage_metadata", None)
        if usage:
            self._last_input_tokens = getattr(usage, "prompt_token_count", 0)
            self._last_output_tokens = getattr(usage, "candidates_token_count", 0)
        return resp.text

    def _generate_anthropic(self, messages: List[Dict[str, str]]) -> str:
        client = self._anthropic_client()
        resp = client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=self.system_prompt,
            messages=messages,
        )
        self._last_input_tokens = resp.usage.input_tokens
        self._last_output_tokens = resp.usage.output_tokens
        return resp.content[0].text

    def _generate_groq(self, messages: List[Dict[str, str]]) -> str:
        client = self._groq_client()
        full_messages = [{"role": "system", "content": self.system_prompt}] + messages
        resp = client.chat.completions.create(
            model=self.model,
            messages=full_messages,
            max_tokens=1024,
            temperature=0.7,
        )
        self._last_input_tokens = resp.usage.prompt_tokens
        self._last_output_tokens = resp.usage.completion_tokens
        return resp.choices[0].message.content

    @property
    def last_latency_ms(self) -> float:
        return self._last_latency_ms

    @property
    def last_token_usage(self) -> Dict[str, int]:
        return {
            "input": self._last_input_tokens,
            "output": self._last_output_tokens,
        }
