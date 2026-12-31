"""Concurrent multimodal annotation client for the local DeepSeek proxy.

The proxy speaks the Anthropic Messages API and
injects credentials itself. This client:
- runs many requests concurrently with a bounded thread pool;
- appends one JSON line per finished item to an output file, so a rerun skips
  items already done (resumable);
- retries transient failures with backoff under a global retry budget, and stops
  submitting new work if the failure rate stays high (quota / outage), instead of
  stacking retries on top of the proxy's own failover.
"""

from __future__ import annotations

import os
import base64
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import requests
from PIL import Image

DEFAULT_URL = os.getenv("IAD_VLM_URL", "")
DEFAULT_MODEL = os.getenv("IAD_VLM_MODEL", "")


def image_block(image: Image.Image | str | Path, max_side: int = 1024, fmt: str = "JPEG") -> dict[str, Any]:
    if not isinstance(image, Image.Image):
        with Image.open(image) as opened:
            image = opened.convert("RGB")
    else:
        image = image.convert("RGB")
    scale = max_side / max(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, quality=92)
    media = "image/jpeg" if fmt == "JPEG" else "image/png"
    return {"type": "image", "source": {"type": "base64", "media_type": media,
                                        "data": base64.b64encode(buffer.getvalue()).decode()}}


@dataclass
class CallResult:
    text: str
    usage: dict[str, Any]
    latency_s: float


class VLMClient:
    def __init__(self, url: str = DEFAULT_URL, model: str = DEFAULT_MODEL, timeout_s: float = 300,
                 max_attempts: int = 4, retry_budget: int = 2000) -> None:
        if not url or not model:
            raise ValueError("Set IAD_VLM_URL and IAD_VLM_MODEL or supply url and model explicitly.")
        self.url = url
        self.model = model
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.retry_budget = retry_budget
        self._lock = threading.Lock()
        self._local = threading.local()

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "s"):
            session = requests.Session()
            session.trust_env = False  # loopback: never through the system proxy
            self._local.s = session
        return self._local.s

    def call(self, content: list[dict[str, Any]], system: str | None = None, max_tokens: int = 2048,
             thinking: bool = False, temperature: float | None = None) -> CallResult:
        body: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens,
                                "messages": [{"role": "user", "content": content}]}
        if system:
            body["system"] = system
        if not thinking:
            body["thinking"] = {"type": "disabled"}
        if temperature is not None:
            body["temperature"] = temperature
        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            start = time.time()
            try:
                response = self._session().post(
                    self.url, json=body, timeout=self.timeout_s,
                    headers={"x-api-key": "dummy", "anthropic-version": "2023-06-01"},
                )
                if response.status_code == 200:
                    data = response.json()
                    text = "".join(c.get("text", "") for c in data.get("content", []) if c.get("type") == "text")
                    return CallResult(text, data.get("usage", {}), time.time() - start)
                last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
                if response.status_code in (400, 401, 403, 413):
                    break  # not transient
            except requests.RequestException as exc:
                last_error = exc
            with self._lock:
                if self.retry_budget <= 0:
                    break
                self.retry_budget -= 1
            time.sleep(min(30, 2 ** attempt))
        raise RuntimeError(f"VLM call failed: {last_error}")


def run_jobs(
    items: Iterable[dict[str, Any]],
    build: Callable[[dict[str, Any]], tuple[list[dict[str, Any]], dict[str, Any]]],
    parse: Callable[[str, dict[str, Any]], dict[str, Any]],
    out_path: str | Path,
    client: VLMClient | None = None,
    workers: int = 64,
    max_failure_rate: float = 0.3,
    min_window: int = 50,
) -> dict[str, int]:
    """items need a unique 'id'. build(item) -> (content blocks, call kwargs);
    parse(text, item) -> result dict (raise ValueError to mark a parse failure)."""
    client = client or VLMClient()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [it for it in items if it["id"] not in done]
    stats = {"skipped": len(done), "ok": 0, "parse_fail": 0, "call_fail": 0, "unexpected_fail": 0}
    write_lock = threading.Lock()
    stop = threading.Event()
    window: list[int] = []

    def work(item: dict[str, Any]) -> None:
        if stop.is_set():
            return
        content, kwargs = build(item)
        try:
            result = client.call(content, **kwargs)
        except RuntimeError as exc:
            record = {"id": item["id"], "status": "call_fail", "error": str(exc)[:300]}
            failed = 1
        else:
            try:
                record = {"id": item["id"], "status": "ok", **parse(result.text, item),
                          "usage": result.usage, "latency_s": round(result.latency_s, 2)}
                failed = 0
            except ValueError as exc:
                record = {"id": item["id"], "status": "parse_fail", "error": str(exc)[:300], "raw": result.text[:2000]}
                failed = 0
        with write_lock:
            stats[record["status"]] += 1
            if record["status"] != "call_fail":
                with out_path.open("a") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            window.append(failed)
            del window[:-200]
            if len(window) >= min_window and sum(window) / len(window) > max_failure_rate:
                stop.set()

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(work, it) for it in todo]
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception:
                with write_lock:
                    stats["unexpected_fail"] += 1
                    window.append(1)
                    del window[:-200]
                    if len(window) >= min_window and sum(window) / len(window) > max_failure_rate:
                        stop.set()
    stats["stopped_early"] = int(stop.is_set())
    return stats


def extract_json(text: str) -> Any:
    """Parse the first valid JSON object/array in a model reply (prefers fenced json blocks)."""
    import re
    decoder = json.JSONDecoder()
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE):
        chunk = m.group(1).strip()
        try:
            value, _ = decoder.raw_decode(chunk)
            return value
        except json.JSONDecodeError:
            continue
    for idx, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = decoder.raw_decode(text[idx:])
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError("no valid JSON in reply")
