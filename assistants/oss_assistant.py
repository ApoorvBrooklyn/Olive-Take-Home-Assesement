import time
import sys
import os
from typing import List, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from assistants.base_assistant import BaseAssistant, SYSTEM_PROMPT


class OSSAssistant(BaseAssistant):
    """
    Open-source assistant using Qwen2.5-0.5B-Instruct.
    Defaults to HuggingFace Inference API (free tier).
    Set OSS_USE_API=false to run locally with transformers.
    """

    def __init__(self, use_api: bool = config.OSS_USE_API):
        super().__init__(name=f"{config.OSS_MODEL_ID} (HF API)" if use_api else f"{config.OSS_MODEL_ID} (local)")
        self.use_api = use_api
        self.model_id = config.OSS_MODEL_ID
        self._client = None
        self._pipeline = None
        self._last_latency_ms: float = 0.0
        self._last_input_tokens: int = 0
        self._last_output_tokens: int = 0

    def _get_client(self):
        if self._client is None:
            from huggingface_hub import InferenceClient
            self._client = InferenceClient(
                model=self.model_id,
                token=config.HF_TOKEN or None,
            )
        return self._client

    def _get_pipeline(self):
        if self._pipeline is None:
            import torch
            from transformers import pipeline as hf_pipeline
            device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
            self._pipeline = hf_pipeline(
                "text-generation",
                model=self.model_id,
                device_map="auto",
                torch_dtype="auto",
            )
        return self._pipeline

    def _generate(self, messages: List[Dict[str, str]]) -> str:
        full_messages = [{"role": "system", "content": self.system_prompt}] + messages
        t0 = time.time()

        try:
            if self.use_api:
                response = self._get_client().chat.completions.create(
                    model=self.model_id,
                    messages=full_messages,
                    max_tokens=512,
                    temperature=0.7,
                )
                text = response.choices[0].message.content or ""
                self._last_input_tokens = getattr(response.usage, "prompt_tokens", 0)
                self._last_output_tokens = getattr(response.usage, "completion_tokens", 0)
            else:
                pipe = self._get_pipeline()
                out = pipe(
                    full_messages,
                    max_new_tokens=512,
                    temperature=0.7,
                    do_sample=True,
                )
                text = out[0]["generated_text"][-1]["content"]
                self._last_input_tokens = 0
                self._last_output_tokens = 0
        except Exception as e:
            text = f"[OSS model error: {e}]"

        self._last_latency_ms = (time.time() - t0) * 1000
        return text

    @property
    def last_latency_ms(self) -> float:
        return self._last_latency_ms

    @property
    def last_token_usage(self) -> Dict[str, int]:
        return {
            "input": self._last_input_tokens,
            "output": self._last_output_tokens,
        }
