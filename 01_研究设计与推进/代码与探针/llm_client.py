"""
MenuLLM — 统一 LLM API 客户端与本地 JSONL 断点缓存层
=====================================================
特性：
1. 自动加载项目根目录 .env（绝不向终端或日志输出密钥明文）。
2. 默认直连 Google Gemini REST API（若本机 127.0.0.1:7897 代理开放且未显式指定代理，自动接入代理）；
   若 .env 配置了 GEMINI_BASE_URL，则自动切换至 OpenAI 兼容协议。
3. 基于请求内容与重复索引 (rep_idx) 生成 SHA-256 键，命中本地 JSONL 缓存则零成本直接返回。
4. 支持线程池并发、自动指数退避重试、token 消耗统计与严格 JSON 提取。
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "01_研究设计与推进" / "实验输出" / "llm_cache"


def load_env_config(env_path: Optional[pathlib.Path] = None) -> Dict[str, str]:
    path = env_path or (PROJECT_ROOT / ".env")
    kv: Dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            kv[k.strip()] = v.strip()
    for env_k in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_BASE_URL", "HTTP_PROXY", "HTTPS_PROXY"):
        if not kv.get(env_k) and os.environ.get(env_k):
            kv[env_k] = os.environ[env_k]
    return kv


def _detect_local_proxy(kv: Dict[str, str]) -> Optional[str]:
    proxy = kv.get("HTTPS_PROXY") or kv.get("HTTP_PROXY") or ""
    if proxy:
        return proxy
    for port in (7897, 7890, 10809):
        sock = socket.socket()
        sock.settimeout(0.5)
        try:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return f"http://127.0.0.1:{port}"
        finally:
            sock.close()
    return None


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    s = raw_text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


@dataclass
class LLMRequest:
    task_id: str
    system_prompt: str
    user_prompt: str
    rep_idx: int = 0
    temperature: float = 0.7
    max_output_tokens: int = 4096
    thinking_level: str = "LOW"
    meta: Optional[Dict[str, Any]] = None


class CachedGeminiClient:
    def __init__(
        self,
        model: Optional[str] = None,
        cache_name: Optional[str] = None,
        timeout: int = 45,
        max_retries: int = 4,
    ) -> None:
        kv = load_env_config()
        self.api_key = kv.get("GEMINI_API_KEY", "")
        if not self.api_key or "请在这里" in self.api_key:
            raise RuntimeError("Missing valid GEMINI_API_KEY in .env")
        self.model = model or kv.get("GEMINI_MODEL", "gemini-4-hydrogen") or "gemini-4-hydrogen"
        self.base_url = kv.get("GEMINI_BASE_URL", "").rstrip("/")
        self.proxy_url = _detect_local_proxy(kv)
        self.timeout = timeout
        self.max_retries = max_retries

        if self.proxy_url:
            self.opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": self.proxy_url, "https": self.proxy_url})
            )
        else:
            self.opener = urllib.request.build_opener()

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", cache_name or self.model)
        self.cache_path = CACHE_DIR / f"{safe_name}.jsonl"
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load_cache()

        self.stats = {
            "cache_hits": 0,
            "api_calls": 0,
            "errors": 0,
            "prompt_tokens": 0,
            "output_tokens": 0,
        }

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if "cache_key" in rec and rec.get("ok"):
                    self._cache[rec["cache_key"]] = rec
            except json.JSONDecodeError:
                continue

    def _make_key(self, req: LLMRequest) -> str:
        obj = {
            "model": self.model,
            "system": req.system_prompt,
            "user": req.user_prompt,
            "rep": req.rep_idx,
            "temp": round(req.temperature, 4),
        }
        if req.thinking_level and req.thinking_level != "LOW":
            obj["thinking"] = req.thinking_level
        payload = json.dumps(obj, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _call_remote(self, req: LLMRequest) -> Tuple[str, int, int]:
        if self.base_url:
            url = (
                self.base_url
                if self.base_url.endswith("/chat/completions")
                else f"{self.base_url}/chat/completions"
            )
            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": req.system_prompt},
                    {"role": "user", "content": req.user_prompt},
                ],
                "temperature": req.temperature,
                "max_tokens": req.max_output_tokens,
                "response_format": {"type": "json_object"},
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            http_req = urllib.request.Request(
                url, data=json.dumps(body).encode("utf-8"), headers=headers
            )
            with self.opener.open(http_req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        gen_cfg: Dict[str, Any] = {
            "temperature": req.temperature,
            "responseMimeType": "application/json",
            "maxOutputTokens": req.max_output_tokens,
        }
        if req.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": req.thinking_level}
        body = {
            "systemInstruction": {"parts": [{"text": req.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": req.user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        http_req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers=headers
        )
        with self.opener.open(http_req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cands = data.get("candidates", [])
        if not cands:
            raise RuntimeError(f"Empty candidates: {str(data)[:200]}")
        parts = cands[0].get("content", {}).get("parts", [])
        text = "".join(pt.get("text", "") for pt in parts if not pt.get("thought") and "text" in pt)
        if not text:
            text = "".join(pt.get("text", "") for pt in parts if "text" in pt)
        usage = data.get("usageMetadata", {})
        return (
            text,
            int(usage.get("promptTokenCount", 0)),
            int(usage.get("candidatesTokenCount", 0)),
        )

    def query_one(
        self,
        req: LLMRequest,
        validator: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> Dict[str, Any]:
        key = self._make_key(req)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self.stats["cache_hits"] += 1
                return {**cached, "task_id": req.task_id, "rep_idx": req.rep_idx}

        last_err = ""
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                raw_text, p_tok, o_tok = self._call_remote(req)
                parsed = extract_json_object(raw_text)
                valid = (parsed is not None) and (validator(parsed) if validator else True)
                if not valid:
                    last_err = f"Invalid JSON schema: {raw_text[:180]}"
                    if attempt + 1 < self.max_retries:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                rec = {
                    "cache_key": key,
                    "task_id": req.task_id,
                    "rep_idx": req.rep_idx,
                    "model": self.model,
                    "ok": bool(valid),
                    "parsed": parsed,
                    "raw_text": raw_text,
                    "prompt_tokens": p_tok,
                    "output_tokens": o_tok,
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "error": "" if valid else last_err,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                with self._lock:
                    self.stats["api_calls"] += 1
                    self.stats["prompt_tokens"] += p_tok
                    self.stats["output_tokens"] += o_tok
                    if not valid:
                        self.stats["errors"] += 1
                    else:
                        self._cache[key] = rec
                        with self.cache_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return rec
            except urllib.error.HTTPError as e:
                body_snip = e.read().decode("utf-8", errors="replace")[:240]
                last_err = f"HTTP {e.code}: {body_snip}"
                wait = (2.0 ** attempt) + (1.5 if e.code == 429 else 0.5)
                time.sleep(wait)
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(1.5 * (attempt + 1))

        with self._lock:
            self.stats["errors"] += 1
        return {
            "cache_key": key,
            "task_id": req.task_id,
            "rep_idx": req.rep_idx,
            "model": self.model,
            "ok": False,
            "parsed": None,
            "raw_text": "",
            "prompt_tokens": 0,
            "output_tokens": 0,
            "latency_s": 0.0,
            "error": last_err,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def run_batch(
        self,
        requests: List[LLMRequest],
        validator: Optional[Callable[[Dict[str, Any]], bool]] = None,
        max_workers: int = 8,
        progress_label: str = "batch",
    ) -> List[Dict[str, Any]]:
        results: List[Optional[Dict[str, Any]]] = [None] * len(requests)
        done = 0
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {
                pool.submit(self.query_one, req, validator): idx
                for idx, req in enumerate(requests)
            }
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                results[idx] = fut.result()
                done += 1
                if done % 25 == 0 or done == len(requests):
                    ok_cnt = sum(1 for r in results if r and r.get("ok"))
                    print(
                        f"  [{progress_label}] {done}/{len(requests)} done "
                        f"(ok={ok_cnt}, hits={self.stats['cache_hits']}, "
                        f"calls={self.stats['api_calls']}, {time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
        return [r for r in results if r is not None]
