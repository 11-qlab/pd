"""Thin Groq client for openai/gpt-oss-120b.

openai/gpt-oss-120b is a REASONING model — it spends tokens on internal
reasoning before any output appears. Practical consequence:
  - max_tokens must be much higher than for a non-reasoning model
  - content can be empty even with a 200 response, if reasoning used
    the whole budget. We must check for that explicitly.
  - The response message may include a `reasoning` field separate from
    `content`. We use `content` for the answer, but fall back to
    `reasoning` only if content is empty and reasoning is short.

Requires GROQ_API_KEY in env. Provides retry on 429, budget guard.
"""
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DAILY_BUDGET_DEFAULT = 200

# Reasoning models need a healthy token budget. For a trivial "say ready"
# prompt, 500 is generous but safe — reasoning typically uses 50-200 tokens.
HEALTH_CHECK_MAX_TOKENS = 500
# For structured JSON output after physics reasoning: 4000 gives ~3000
# reasoning + ~1000 output, enough for a 5-parameter function body.
DEFAULT_MAX_TOKENS = 4000


class GroqClient:
    _daily_calls = 0
    _daily_reset = None

    @staticmethod
    def _load_key():
        """Key resolution order:
           1. Explicit argument (rarely used)
           2. GROQ_API_KEY env var (for CI / one-off)
           3. ~/.config/purediscover/groq.key  (permanent setup)
           4. ~/.purediscover_groq_key         (fallback)
           5. ./.groq.key                      (project-local)
        If a file is used, warn if permissions are loose."""
        key = os.environ.get("GROQ_API_KEY")
        if key:
            return key.strip()
        candidates = [
            Path.home() / ".config" / "purediscover" / "groq.key",
            Path.home() / ".purediscover_groq_key",
            Path.cwd() / ".groq.key",
        ]
        for path in candidates:
            try:
                if not path.exists():
                    continue
                # Warn (not error) on loose perms — the key still works
                mode = path.stat().st_mode
                if mode & 0o077:
                    print(f"  warning: {path} is group/world readable — "
                          f"fix with: chmod 600 {path}")
                return path.read_text().strip()
            except Exception:
                continue
        return None

    def __init__(self, api_key=None, model=DEFAULT_MODEL,
                 endpoint=DEFAULT_ENDPOINT, max_retries=3):
        self.api_key = api_key or self._load_key()
        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY not found. Options:\n"
                "  export GROQ_API_KEY='gsk_...'\n"
                "  OR write to ~/.config/purediscover/groq.key (chmod 600)\n"
                "  OR write to ./.groq.key in the working directory"
            )
        self.model = model
        self.endpoint = endpoint
        self.max_retries = max_retries

    def _budget_check(self):
        import datetime
        today = datetime.date.today()
        if GroqClient._daily_reset != today:
            GroqClient._daily_reset = today
            GroqClient._daily_calls = 0
        if GroqClient._daily_calls >= DAILY_BUDGET_DEFAULT:
            raise RuntimeError(
                f"daily budget of {DAILY_BUDGET_DEFAULT} Groq calls exhausted"
            )

    def chat(self, messages, temperature=0.2, max_tokens=DEFAULT_MAX_TOKENS,
             response_format=None, timeout=120):
        self._budget_check()
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            body["response_format"] = response_format
        data = json.dumps(body).encode()

        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                self.endpoint, data=data,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "purediscover-scientist/0.3",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode()
                result = json.loads(raw)
                GroqClient._daily_calls += 1

                choice = result["choices"][0]
                finish_reason = choice.get("finish_reason", "?")
                msg = choice["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning") or ""

                # Empty content with a truncated finish_reason means the
                # reasoning burned the whole token budget. Raise so the
                # caller can retry with a higher max_tokens.
                if not content.strip():
                    if finish_reason == "length":
                        raise RuntimeError(
                            f"model produced empty content (finish_reason=length, "
                            f"reasoning_len={len(reasoning)}). Increase max_tokens."
                        )
                    if reasoning.strip() and len(reasoning) < 2000:
                        # Short reasoning but no content — use reasoning
                        # as fallback. Better than nothing.
                        return reasoning
                    raise RuntimeError(
                        f"model returned empty content "
                        f"(finish_reason={finish_reason}, "
                        f"reasoning_len={len(reasoning)})"
                    )

                return content

            except urllib.error.HTTPError as e:
                status = e.code
                detail = e.read().decode()[:500] if e.fp else ""
                if status in (429, 500, 502, 503) and attempt < self.max_retries - 1:
                    # On 429, back off much longer — free tier limits are tight
                    wait = (15 * (2 ** attempt)) if status == 429 else (2 ** attempt)
                    print(f"    groq {status}, retry in {wait}s...")
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"groq {status}: {detail}")
            except urllib.error.URLError as e:
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"groq network error: {e}")

    def chat_json(self, messages, max_tokens=DEFAULT_MAX_TOKENS, **kwargs):
        # Try JSON mode first
        try:
            raw = self.chat(messages,
                            response_format={"type": "json_object"},
                            max_tokens=max_tokens, **kwargs)
            return json.loads(raw)
        except RuntimeError as e:
            # Empty content or JSON validation failure — retry without
            # response_format, relying on prompt to produce JSON.
            if "json_validate_failed" not in str(e) and "empty content" not in str(e):
                raise
        # Second attempt without structured output constraint
        raw = self.chat(messages, max_tokens=max_tokens, **kwargs)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            import re
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                return json.loads(m.group(0))
            raise RuntimeError(
                f"could not extract JSON from response: {raw[:200]}"
            )


def ask_groq(prompt, system=None, json_mode=False,
             max_tokens=DEFAULT_MAX_TOKENS, **kwargs):
    client = GroqClient()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    if json_mode:
        return client.chat_json(messages, max_tokens=max_tokens, **kwargs)
    return client.chat(messages, max_tokens=max_tokens, **kwargs)


def health_check():
    """Real health check — validates that the model returns non-empty content."""
    import time
    if not GroqClient._load_key():
        return {"ok": False,
                "error": "no API key (env or ~/.config/purediscover/groq.key)"}
    t0 = time.time()
    try:
        client = GroqClient()
        r = client.chat(
            [{"role": "user",
              "content": "Reply with the single word: ready"}],
            max_tokens=HEALTH_CHECK_MAX_TOKENS, temperature=0.0,
        )
        response = r.strip()
        # Empty content is a FAILURE, not a success
        if not response:
            return {"ok": False, "error": "empty response",
                    "model": client.model,
                    "latency_s": round(time.time() - t0, 2)}
        return {"ok": True, "model": client.model,
                "latency_s": round(time.time() - t0, 2),
                "response": response[:100]}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
