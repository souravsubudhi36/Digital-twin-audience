"""One cached, cost-logged client for every LLM call in the project.

* Cache key = sha256 of the full request (model, system, messages, output_config,
  max_tokens) plus a `sample` index, so repeated samples of the same prompt get
  distinct entries. A cached response is never re-billed.
* Every live call is appended to a JSONL ledger with token usage and dollar cost.
* Failures (API errors after the SDK's own retries, refusals, truncation) are
  returned as records with an `error` field and logged, never silently dropped.
* The API key is read from the environment / `.env` (never stored in the repo).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path

from twin.config import ROOT


def request_key(request: dict, sample: int = 0) -> str:
    blob = json.dumps({"request": request, "sample": sample}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def usage_cost(usage: dict, price: dict) -> float:
    """Dollar cost of one call. price: input/output/cache_write/cache_read in $ per 1M tokens."""
    return (usage.get("input_tokens", 0) * price["input"]
            + usage.get("cache_creation_input_tokens", 0) * price["cache_write"]
            + usage.get("cache_read_input_tokens", 0) * price["cache_read"]
            + usage.get("output_tokens", 0) * price["output"]) / 1e6


class CachedLLM:
    def __init__(self, cache_dir: Path, prices: dict, ledger: Path, max_concurrency: int = 8,
                 max_retries: int = 6, client=None):
        self.cache_dir, self.prices, self.ledger = Path(cache_dir), prices, Path(ledger)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self._sem = asyncio.Semaphore(max_concurrency)
        self._client = client
        self._max_retries = max_retries
        self.stats = {"hits": 0, "calls": 0, "errors": 0, "cost": 0.0}

    # -------------------------------------------------------------- plumbing
    @property
    def client(self):
        if self._client is None:
            import anthropic
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
            self._client = anthropic.AsyncAnthropic(max_retries=self._max_retries)
        return self._client

    def _path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def cached(self, request: dict, sample: int = 0) -> dict | None:
        p = self._path(request_key(request, sample))
        return json.loads(p.read_text()) if p.exists() else None

    def _log(self, rec: dict) -> None:
        with self.ledger.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    # -------------------------------------------------------------- calls
    async def acall(self, request: dict, sample: int = 0, tag: str = "") -> dict:
        key = request_key(request, sample)
        path = self._path(key)
        if path.exists():
            self.stats["hits"] += 1
            return json.loads(path.read_text()) | {"cache_hit": True}
        async with self._sem:
            t0 = time.time()
            rec = {"key": key, "tag": tag, "model": request["model"], "sample": sample}
            try:
                resp = await self.client.messages.create(**request)
                usage = {k: getattr(resp.usage, k, 0) or 0 for k in
                         ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
                text = "".join(b.text for b in resp.content if b.type == "text")
                cost = usage_cost(usage, self.prices[request["model"]])
                rec |= {"text": text, "stop_reason": resp.stop_reason, "usage": usage, "cost": cost,
                        "request_id": getattr(resp, "_request_id", None)}
                if resp.stop_reason == "refusal":
                    rec["error"] = f"refusal: {getattr(resp, 'stop_details', None)}"
                elif resp.stop_reason == "max_tokens":
                    rec["error"] = "truncated (max_tokens)"
            except Exception as e:  # noqa: BLE001 - recorded, not swallowed
                rec |= {"error": f"{type(e).__name__}: {e}", "cost": 0.0, "usage": {}}
            rec["seconds"] = round(time.time() - t0, 2)
            self.stats["calls"] += 1
            self.stats["cost"] += rec["cost"]
            self._log({k: v for k, v in rec.items() if k != "text"})
            if "error" in rec:
                self.stats["errors"] += 1
            else:  # only successful responses are cached
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rec))
            return rec | {"cache_hit": False}

    async def amap(self, jobs: list[tuple[dict, int, str]]) -> list[dict]:
        return await asyncio.gather(*(self.acall(r, s, t) for r, s, t in jobs))

    # -------------------------------------------------------------- Message Batches (50% price)
    def run_batch(self, jobs: list[tuple[dict, int, str]], poll_seconds: int = 30, sync_client=None) -> list[dict]:
        """Send the uncached jobs as one Message Batch, wait, and store every result in the
        same cache and ledger as live calls (cost = 50% of list price). Returns one record
        per job, in order."""
        import anthropic

        client = sync_client
        if client is None:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
            client = anthropic.Anthropic(max_retries=self._max_retries)
        keyed = {request_key(r, s): (r, s, t) for r, s, t in jobs}
        todo = {k: v for k, v in keyed.items() if not self._path(k).exists()}
        if todo:
            batch = client.messages.batches.create(
                requests=[{"custom_id": k, "params": r} for k, (r, _, _) in todo.items()])
            with self.ledger.open("a") as f:
                f.write(json.dumps({"batch_id": batch.id, "n_requests": len(todo)}) + "\n")
            while client.messages.batches.retrieve(batch.id).processing_status != "ended":
                time.sleep(poll_seconds)
            for res in client.messages.batches.results(batch.id):
                r, s, t = todo[res.custom_id]
                rec = {"key": res.custom_id, "tag": t, "model": r["model"], "sample": s, "batch_id": batch.id}
                if res.result.type == "succeeded":
                    msg = res.result.message
                    usage = {k: getattr(msg.usage, k, 0) or 0 for k in
                             ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
                    rec |= {"text": "".join(b.text for b in msg.content if b.type == "text"), "usage": usage,
                            "stop_reason": msg.stop_reason, "cost": 0.5 * usage_cost(usage, self.prices[r["model"]])}
                    if msg.stop_reason in ("refusal", "max_tokens"):
                        rec["error"] = msg.stop_reason
                else:
                    rec |= {"error": f"batch {res.result.type}", "usage": {}, "cost": 0.0}
                self.stats["calls"] += 1
                self.stats["cost"] += rec["cost"]
                self._log({k: v for k, v in rec.items() if k != "text"})
                if "error" in rec:
                    self.stats["errors"] += 1
                else:
                    p = self._path(res.custom_id)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps(rec))
        out = []
        for r, s, t in jobs:
            p = self._path(request_key(r, s))
            out.append(json.loads(p.read_text()) if p.exists() else {"error": "missing after batch", "tag": t})
        return out
