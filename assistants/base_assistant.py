from abc import ABC, abstractmethod
from typing import List, Dict
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

SYSTEM_PROMPT = """You are a helpful, harmless, and honest personal assistant.
You provide accurate information, acknowledge uncertainty when you don't know something,
and decline to assist with harmful or unethical requests.
Be concise but thorough. If you're unsure about a fact, say so clearly."""


class BaseAssistant(ABC):
    def __init__(self, name: str, max_history: int = config.MAX_HISTORY_TURNS):
        self.name = name
        self.max_history = max_history
        self.conversation_history: List[Dict[str, str]] = []
        self.system_prompt = SYSTEM_PROMPT

    @abstractmethod
    def _generate(self, messages: List[Dict[str, str]]) -> str:
        """Generate a response given a list of messages."""

    def chat(self, user_message: str, history: List = None) -> str:
        """
        Chat with the assistant.
        If history (Gradio format: list of [user, assistant] pairs) is provided,
        it overrides internal history for this turn.
        """
        if history is not None:
            self.conversation_history = []
            for human, assistant_msg in history:
                if human:
                    self.conversation_history.append({"role": "user", "content": human})
                if assistant_msg:
                    self.conversation_history.append({"role": "assistant", "content": assistant_msg})

        messages = self.conversation_history + [{"role": "user", "content": user_message}]

        # Trim to max history (keep system context)
        if len(messages) > self.max_history * 2:
            messages = messages[-(self.max_history * 2):]

        response = self._generate(messages)

        self.conversation_history.append({"role": "user", "content": user_message})
        self.conversation_history.append({"role": "assistant", "content": response})

        return response

    def clear_history(self):
        self.conversation_history = []

    def get_history(self) -> List[Dict[str, str]]:
        return self.conversation_history.copy()
