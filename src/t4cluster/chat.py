"""Chat with the cluster through its OpenAI-compatible API."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from openai import OpenAI

# The 8-T4 cluster produces well under one token per second, so a reply can take many minutes.
DEFAULT_TIMEOUT_S = 3600.0


@dataclass
class ChatSession:
    """A conversation that keeps its history. `send` streams the reply as it is generated."""

    base_url: str
    system_prompt: str | None = None
    max_tokens: int = 256
    temperature: float = 0.7
    timeout_s: float = DEFAULT_TIMEOUT_S
    messages: list[dict[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # llama-server ignores the key, but the SDK requires one.
        self._client = OpenAI(base_url=f"{self.base_url}/v1", api_key="not-needed",
                              timeout=self.timeout_s, max_retries=0)
        if self.system_prompt and not self.messages:
            self.messages.append({"role": "system", "content": self.system_prompt})

    def send(self, text: str) -> Iterator[str]:
        """Yield the reply piece by piece. History is updated only if the reply completes."""
        pending = [*self.messages, {"role": "user", "content": text}]
        stream = self._client.chat.completions.create(
            model="default",  # llama-server serves the single model it loaded
            messages=pending, max_tokens=self.max_tokens, temperature=self.temperature, stream=True)
        parts = []
        try:
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    parts.append(chunk.choices[0].delta.content)
                    yield parts[-1]
        finally:
            stream.close()
        self.messages = [*pending, {"role": "assistant", "content": "".join(parts)}]

    def ask(self, text: str) -> str:
        return "".join(self.send(text))
