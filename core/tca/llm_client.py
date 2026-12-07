"""OpenRouter chat client with response memoization, replay and call records.

Modes
-----
``live``    call the API; responses are memoized on disk by request hash
``replay``  answer only from the memo cache; a missing entry is an error
``mock``    deterministic offline responses for tests and smoke runs

Each call returns a record (model, provider, tokens, cost, latency, cache flag,
prompt hash) which the optimizer stores with the run.  The API key is read from
the environment and is never written to any record.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, Optional

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class LLMUnavailable(RuntimeError):
    pass


def _key_from_dotenv(name: str) -> Optional[str]:
    """Read ``name`` from the git-ignored ``.env`` at the repository root, if present."""
    path = Path(__file__).resolve().parents[2] / ".env"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        k, sep, v = line.strip().partition("=")
        if sep and k.strip() == name and not k.strip().startswith("#"):
            return v.strip().strip('"').strip("'") or None
    return None


class LLMClient:
    def __init__(self, model: str, mode: str = "live", provider_order: Optional[list] = None,
                 temperature: float = 0.0, max_tokens: int = 400,
                 reasoning_effort: Optional[str] = None, structured: str = "json_schema",
                 cache_dir: Optional[str] = "results/tca/llm_cache",
                 api_key_env: str = "OPENROUTER_API_KEY", timeout: float = 60.0,
                 max_retries: int = 2, url: str = OPENROUTER_URL,
                 mock_fn: Optional[Callable[[str, str], str]] = None):
        if mode not in ("live", "replay", "mock"):
            raise ValueError(mode)
        self.model = model
        self.mode = mode
        self.provider_order = provider_order or []
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.structured = structured            # json_schema | json_object | none
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.max_retries = max_retries
        self.url = url
        self.mock_fn = mock_fn

    # ------------------------------------------------------------- helpers
    def _request_body(self, system: str, user: str, schema: Optional[dict]) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "usage": {"include": True},
        }
        if self.structured == "json_schema" and schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "advice", "strict": True, "schema": schema}}
        elif self.structured in ("json_schema", "json_object"):
            body["response_format"] = {"type": "json_object"}
        if self.provider_order:
            body["provider"] = {"order": list(self.provider_order), "allow_fallbacks": False,
                                "require_parameters": True}
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort, "exclude": True}
        return body

    def request_hash(self, body: dict) -> str:
        canonical = json.dumps(body, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Optional[Path]:
        if not self.cache_dir:
            return None
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> Optional[dict]:
        p = self._cache_path(key)
        if p and p.exists():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return None

    def _cache_put(self, key: str, entry: dict):
        p = self._cache_path(key)
        if not p:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False)
        os.replace(tmp, p)

    # ---------------------------------------------------------------- call
    def complete(self, system: str, user: str, schema: Optional[dict] = None) -> Dict:
        body = self._request_body(system, user, schema)
        key = self.request_hash(body)
        record = dict(model=self.model, prompt_hash=key, cached=False, provider=None,
                      prompt_tokens=0, completion_tokens=0, reasoning_tokens=0, cost=0.0,
                      latency=0.0, error=None, text=None, mode=self.mode)

        if self.mode == "mock":
            record.update(text=self.mock_fn(system, user) if self.mock_fn else "{}",
                          provider="mock", cached=True)
            return record

        hit = self._cache_get(key)
        if hit is not None:
            record.update({k: hit.get(k) for k in ("text", "provider", "prompt_tokens",
                                                   "completion_tokens", "reasoning_tokens")})
            record.update(cached=True, cost=0.0, original_cost=hit.get("cost", 0.0))
            return record
        if self.mode == "replay":
            raise LLMUnavailable(f"replay cache miss for request {key[:12]}")

        api_key = os.environ.get(self.api_key_env) or _key_from_dotenv(self.api_key_env)
        if not api_key:
            raise LLMUnavailable(f"environment variable {self.api_key_env} is not set")

        import requests  # local import keeps mock/replay usable without network deps
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                   "X-Title": "TCA optimizer experiments"}
        last_err = None
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                resp = requests.post(self.url, headers=headers, json=body, timeout=self.timeout)
                record["latency"] = time.time() - t0
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = f"http {resp.status_code}"
                    time.sleep(2 ** attempt)
                    continue
                data = resp.json()
                if "error" in data:
                    last_err = str(data["error"])[:300]
                    break
                usage = data.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                record.update(
                    text=data["choices"][0]["message"].get("content"),
                    provider=data.get("provider"),
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    reasoning_tokens=details.get("reasoning_tokens", 0) or 0,
                    cost=float(usage.get("cost", 0.0) or 0.0),
                    attempts=attempt + 1)
                self._cache_put(key, {k: record[k] for k in (
                    "text", "provider", "prompt_tokens", "completion_tokens",
                    "reasoning_tokens", "cost", "model")})
                return record
            except Exception as exc:  # network errors are recorded, not raised
                last_err = f"{type(exc).__name__}: {str(exc)[:200]}"
                time.sleep(1 + attempt)
        record["error"] = last_err or "unknown error"
        return record
