"""Client for any service with the OpenAI chat format (GitHub Models, OpenAI, Mistral, Ollama, vLLM...)."""

import json
import os
import time

import requests


class ModelError(Exception):
    pass


def as_call(message: dict, name: str, n: int) -> dict:
    """The JSON text of a constrained reply, in the form of a tool call."""
    text = message.get("content") or "{}"
    try:
        json.loads(text)
    except ValueError:
        return message
    return {"content": "", "tool_calls": [{"id": f"forced_{n}", "type": "function", "function": {
        "name": name, "arguments": text}}]}


class ChatModel:
    def __init__(self, model: str | None = None, url: str | None = None, key: str | None = None):
        self.model = model or os.environ["LLM_MODEL"]
        self.url = (url or os.environ["LLM_BASE_URL"]).rstrip("/") + "/chat/completions"
        self.key = key or os.getenv("LLM_API_KEY", "")
        self.calls = self.tokens = 0

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": 0}
        forced = tools[0]["function"] if len(tools) == 1 else None
        if forced:  # some servers ignore tool_choice, but all of them constrain JSON output to a schema
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": forced["name"], "schema": forced["parameters"]}}
        else:
            body |= {"tools": tools, "tool_choice": "required"}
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
            message = data["choices"][0]["message"]
            return as_call(message, forced["name"], self.calls) if forced else message
        raise ModelError("the model service keeps refusing")
