"""Client for any service with the OpenAI chat format (GitHub Models, OpenAI, Mistral, Ollama, vLLM...)."""

import os
import time

import requests


class ModelError(Exception):
    pass


class ChatModel:
    def __init__(self, model: str | None = None, url: str | None = None, key: str | None = None):
        self.model = model or os.environ["LLM_MODEL"]
        self.url = (url or os.environ["LLM_BASE_URL"]).rstrip("/") + "/chat/completions"
        self.key = key or os.getenv("LLM_API_KEY", "")
        self.calls = self.tokens = 0

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "required",
                "temperature": 0}
        for attempt in range(5):
            r = requests.post(self.url, json=body, headers={"Authorization": f"Bearer {self.key}"}, timeout=900)
            if r.status_code == 429 or r.status_code >= 500:
                wait = int(r.headers.get("Retry-After") or 10 * 2**attempt)
                if wait > 300:
                    raise ModelError(f"quota reached, retry in {wait} s")
                time.sleep(wait)
                continue
            if r.status_code != 200:
                raise ModelError(f"{r.status_code}: {r.text[:300]}")
            data = r.json()
            self.calls += 1
            self.tokens += data.get("usage", {}).get("total_tokens", 0)
            return data["choices"][0]["message"]
        raise ModelError("the model service keeps refusing")
