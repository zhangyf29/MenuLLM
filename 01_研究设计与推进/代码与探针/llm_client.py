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
import http.client
import json
import os
import pathlib
import re
import socket
import ssl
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
    for env_k in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_BASE_URL",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_BASE_URL",
        "HTTP_PROXY",
        "HTTPS_PROXY",
    ):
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
    temperature: Optional[float] = 0.7
    max_output_tokens: int = 4096
    thinking_level: str = "LOW"
    include_thoughts: bool = True
    meta: Optional[Dict[str, Any]] = None


class CachedGeminiClient:
    def __init__(
        self,
        model: Optional[str] = None,
        cache_name: Optional[str] = None,
        timeout: int = 180,
        max_retries: int = 4,
    ) -> None:
        kv = load_env_config()
        self.model = model or kv.get("GEMINI_MODEL", "gemini-4-hydrogen") or "gemini-4-hydrogen"
        self.provider = "deepseek" if "deepseek" in self.model.lower() else "gemini"
        if self.provider == "deepseek":
            self.api_key = kv.get("DEEPSEEK_API_KEY", "")
            if not self.api_key or "请在这里" in self.api_key:
                raise RuntimeError("Missing valid DEEPSEEK_API_KEY in .env")
            self.base_url = (kv.get("DEEPSEEK_BASE_URL", "") or "https://api.deepseek.com").rstrip("/")
            # DeepSeek domestic endpoint works directly without local proxy; allow explicit override if needed
            self.proxy_url = kv.get("DEEPSEEK_PROXY") or None
        else:
            self.api_key = kv.get("GEMINI_API_KEY", "")
            if not self.api_key or "请在这里" in self.api_key:
                raise RuntimeError("Missing valid GEMINI_API_KEY in .env")
            self.base_url = kv.get("GEMINI_BASE_URL", "").rstrip("/")
            self.proxy_url = _detect_local_proxy(kv)
        self.timeout = max(timeout, 480) if self.provider == "deepseek" else max(timeout, 180)
        self.max_retries = max_retries

        self._direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._proxy_opener = (
            urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": self.proxy_url, "https": self.proxy_url})
            )
            if self.proxy_url
            else None
        )
        self.opener = self._proxy_opener or self._direct_opener

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", cache_name or self.model)
        self.cache_path = CACHE_DIR / f"{safe_name}.jsonl"
        self.errors_path = self.cache_path.with_suffix(".errors.jsonl")
        self.batch_raw_dir = CACHE_DIR / "batch_raw"
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load_cache()

        self.stats = {
            "cache_hits": 0,
            "api_calls": 0,
            "errors": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "thoughts_tokens": 0,
            "est_cost_usd": 0.0,
        }

    def _estimate_cost_usd(
        self,
        p_tok: int,
        cached_tok: int,
        o_tok: int,
        th_tok: int,
        batch_discount: float = 1.0,
    ) -> float:
        m = self.model.lower()
        if "deepseek" in m:
            # DeepSeek official 2026 rates (off-peak 50% off on weekends / outside UTC 01-04 & 06-10 Mon-Fri)
            # Note: OpenAI-format completion_tokens already includes reasoning_tokens
            if "pro" in m or "reasoner" in m:
                r_in, r_cache, r_out = 1.32, 0.044, 3.96
            else:
                r_in, r_cache, r_out = 0.30, 0.006, 1.20
            tm_utc = time.gmtime()
            is_peak = (tm_utc.tm_wday < 5) and (
                (1 <= tm_utc.tm_hour < 4) or (6 <= tm_utc.tm_hour < 10)
            )
            offpeak_mult = 1.0 if is_peak else 0.5
            non_cached = max(0, p_tok - cached_tok)
            return batch_discount * offpeak_mult * (non_cached * r_in + cached_tok * r_cache + o_tok * r_out) / 1_000_000.0
        if "carbon" in m or "argon" in m:
            r_in, r_cache, r_out = 4.00, 0.20, 20.00
        elif "neon" in m:
            r_in, r_cache, r_out = 3.00, 0.15, 15.00
        elif "hydrogen" in m or "helium" in m:
            r_in, r_cache, r_out = 1.50, 0.075, 7.50
        else:
            r_in, r_cache, r_out = 1.50, 0.075, 7.50
        non_cached = max(0, p_tok - cached_tok)
        return batch_discount * (non_cached * r_in + cached_tok * r_cache + (o_tok + th_tok) * r_out) / 1_000_000.0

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
        temp_val: Any = "default" if req.temperature is None else round(float(req.temperature), 4)
        obj: Dict[str, Any] = {
            "model": self.model,
            "system": req.system_prompt,
            "user": req.user_prompt,
            "rep": req.rep_idx,
            "temp": temp_val,
        }
        if req.thinking_level and req.thinking_level != "LOW":
            obj["thinking"] = req.thinking_level
        # Prevent new DeepSeek MEDIUM (-> high) calls from silently hitting legacy MEDIUM (-> low) cache entries
        if self.provider == "deepseek" and (req.thinking_level or "").upper() == "MEDIUM":
            obj["reasoning_effort"] = "high"
        # Isolate Gemini full-thoughts records from legacy caches that did not request includeThoughts
        if self.provider == "gemini" and req.include_thoughts:
            obj["include_thoughts"] = True
        payload = json.dumps(obj, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _record_error_jsonl(self, rec: Dict[str, Any]) -> None:
        with self.errors_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _build_gemini_request_body(self, req: LLMRequest) -> Dict[str, Any]:
        tl_up = (req.thinking_level or "").upper()
        # 32768 eliminates MNAR truncation on Gemini MEDIUM/HIGH edge deliberations (zero cache_key change)
        eff_max_tok = max(req.max_output_tokens, 32768) if tl_up in ("MEDIUM", "HIGH") else req.max_output_tokens
        gen_cfg: Dict[str, Any] = {
            "responseMimeType": "application/json",
            "maxOutputTokens": eff_max_tok,
        }
        if req.temperature is not None:
            gen_cfg["temperature"] = req.temperature
        if req.thinking_level:
            tcfg: Dict[str, Any] = {"thinkingLevel": req.thinking_level}
            if req.include_thoughts:
                tcfg["includeThoughts"] = True
            gen_cfg["thinkingConfig"] = tcfg
        return {
            "systemInstruction": {"parts": [{"text": req.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": req.user_prompt}]}],
            "generationConfig": gen_cfg,
        }

    def _parse_gemini_candidate_response(
        self,
        data: Dict[str, Any],
        req: LLMRequest,
        req_body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, int, int, int, int, str, str, Dict[str, Any], Dict[str, Any]]:
        cands = data.get("candidates", [])
        if not cands:
            raise RuntimeError(f"Empty candidates: {str(data)[:300]}")
        cand0 = cands[0]
        parts = cand0.get("content", {}).get("parts", [])
        text = "".join(pt.get("text", "") for pt in parts if not pt.get("thought") and "text" in pt)
        reasoning_text = "".join(pt.get("text", "") for pt in parts if pt.get("thought") and "text" in pt)
        finish_reason = str(cand0.get("finishReason") or "")
        # Only fall back to all parts when there is no explicit thought part separating them
        if not text and not reasoning_text:
            text = "".join(pt.get("text", "") for pt in parts if "text" in pt)
        usage = data.get("usageMetadata", {})
        gen_cfg = (req_body or {}).get("generationConfig", {})
        req_params = {
            "maxOutputTokens": gen_cfg.get("maxOutputTokens"),
            "temperature": gen_cfg.get("temperature"),
            "thinkingConfig": gen_cfg.get("thinkingConfig"),
            "thinking_level": req.thinking_level,
            "include_thoughts": req.include_thoughts,
        }
        return (
            text,
            int(usage.get("promptTokenCount", 0)),
            int(usage.get("candidatesTokenCount", 0)),
            int(usage.get("thoughtsTokenCount", 0)),
            int(usage.get("cachedContentTokenCount", 0)),
            reasoning_text,
            finish_reason,
            req_params,
            data,
        )

    @staticmethod
    def _is_pre_send_connect_error(exc: Exception) -> bool:
        """True only when failure clearly occurred before sending HTTP bytes (DNS / TCP connect / TLS handshake)."""
        reason = getattr(exc, "reason", exc)
        return isinstance(reason, (ssl.SSLError, ConnectionRefusedError, socket.gaierror))

    def _http_json_with_retry(
        self,
        url: str,
        headers: Dict[str, str],
        data: Optional[bytes] = None,
        timeout: int = 180,
        retries: int = 5,
        allow_post_send_retry: bool = True,
    ) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        with self._lock:
            active_opener = self.opener
        retry_http_codes = (429, 500, 502, 503, 504) if allow_post_send_retry else (429, 503)
        for attempt in range(retries):
            # Build a fresh Request each attempt: urllib ProxyHandler mutates Request.type/host in-place on first open()
            http_req = urllib.request.Request(url, data=data, headers=dict(headers))
            try:
                with active_opener.open(http_req, timeout=timeout) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                with self._lock:
                    if active_opener is not self.opener:
                        self.opener = active_opener
                return out
            except urllib.error.HTTPError as e:
                body_snip = e.read().decode("utf-8", errors="replace")[:320]
                if e.code in retry_http_codes and attempt + 1 < retries:
                    time.sleep((2.0 ** attempt) + (1.5 if e.code == 429 else 0.5))
                    last_exc = RuntimeError(f"HTTP {e.code}: {body_snip}")
                    continue
                raise RuntimeError(f"HTTP {e.code}: {body_snip}") from e
            except Exception as e:
                last_exc = e
                if (not allow_post_send_retry) and (not self._is_pre_send_connect_error(e)):
                    raise
                # On transport/TLS errors (e.g. local proxy SSLEOFError when TUN mode is active), alternate proxy <-> direct
                if self._proxy_opener is not None and attempt + 1 < retries:
                    active_opener = (
                        self._direct_opener
                        if active_opener is self._proxy_opener
                        else self._proxy_opener
                    )
                if attempt + 1 < retries:
                    time.sleep(min(20.0, 1.5 * (2.0 ** attempt)))
                    continue
                raise
        raise RuntimeError(f"HTTP request failed after {retries} retries: {last_exc}")

    def _call_remote(self, req: LLMRequest) -> Tuple[str, int, int, int, int, str, str, Dict[str, Any], Dict[str, Any]]:
        if self.base_url:
            url = (
                self.base_url
                if self.base_url.endswith("/chat/completions")
                else f"{self.base_url}/chat/completions"
            )
            tl_up = (req.thinking_level or "LOW").upper()
            ds_max_tok = 131072 if tl_up == "MAX" else (65536 if tl_up in ("MEDIUM", "HIGH") else 32768)
            body: Dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": req.system_prompt},
                    {"role": "user", "content": req.user_prompt},
                ],
                "max_tokens": max(req.max_output_tokens, ds_max_tok) if self.provider == "deepseek" else req.max_output_tokens,
                "response_format": {"type": "json_object"},
            }
            if self.provider == "deepseek":
                tl = tl_up
                if tl == "NONE":
                    body["thinking"] = {"type": "disabled"}
                    if req.temperature is not None:
                        body["temperature"] = req.temperature
                else:
                    body["thinking"] = {"type": "enabled"}
                    effort_map = {"LOW": "low", "MEDIUM": "high", "HIGH": "high", "MAX": "max"}
                    body["reasoning_effort"] = effort_map.get(tl, "low")
            else:
                if req.temperature is not None:
                    body["temperature"] = req.temperature
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            http_req = urllib.request.Request(
                url, data=json.dumps(body).encode("utf-8"), headers=headers
            )
            try:
                with self.opener.open(http_req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 400 and self.provider == "deepseek" and body["max_tokens"] > 65536:
                    body["max_tokens"] = 65536
                    http_req = urllib.request.Request(
                        url, data=json.dumps(body).encode("utf-8"), headers=headers
                    )
                    with self.opener.open(http_req, timeout=self.timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                else:
                    raise
            choice0 = data["choices"][0]
            msg = choice0["message"]
            text = msg.get("content") or ""
            reasoning_text = msg.get("reasoning_content") or msg.get("reasoning") or ""
            finish_reason = str(choice0.get("finish_reason") or "")
            usage = data.get("usage", {})
            c_det = usage.get("completion_tokens_details") or {}
            p_det = usage.get("prompt_tokens_details") or {}
            cached_tok = int(
                usage.get("prompt_cache_hit_tokens", 0) or p_det.get("cached_tokens", 0)
            )
            req_params = {
                "max_tokens": body.get("max_tokens"),
                "thinking": body.get("thinking"),
                "reasoning_effort": body.get("reasoning_effort"),
                "temperature": body.get("temperature"),
                "thinking_level": req.thinking_level,
            }
            return (
                text,
                int(usage.get("prompt_tokens", 0)),
                int(usage.get("completion_tokens", 0)),
                int(c_det.get("reasoning_tokens", 0)),
                cached_tok,
                reasoning_text,
                finish_reason,
                req_params,
                data,
            )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = self._build_gemini_request_body(req)
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        http_req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers=headers
        )
        with self.opener.open(http_req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return self._parse_gemini_candidate_response(data, req, body)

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
        last_rec: Optional[Dict[str, Any]] = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                raw_text, p_tok, o_tok, th_tok, cache_tok, reasoning_text, finish_reason, req_params, raw_response = self._call_remote(req)
                parsed = extract_json_object(raw_text)
                valid = (parsed is not None) and (validator(parsed) if validator else True)
                last_err = "" if valid else f"Invalid JSON schema (finish_reason={finish_reason}): {raw_text[:180]}"
                rec = {
                    "cache_key": key,
                    "task_id": req.task_id,
                    "rep_idx": req.rep_idx,
                    "model": self.model,
                    "ok": bool(valid),
                    "parsed": parsed,
                    "raw_text": raw_text,
                    "reasoning_text": reasoning_text,
                    "finish_reason": finish_reason,
                    "request_params": req_params,
                    "raw_response": raw_response,
                    "prompt_tokens": p_tok,
                    "cached_tokens": cache_tok,
                    "output_tokens": o_tok,
                    "thoughts_tokens": th_tok,
                    "batch_api": False,
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "error": last_err,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                inc_cost = self._estimate_cost_usd(p_tok, cache_tok, o_tok, th_tok, batch_discount=1.0)
                with self._lock:
                    self.stats["api_calls"] += 1
                    self.stats["prompt_tokens"] += p_tok
                    self.stats["cached_tokens"] += cache_tok
                    self.stats["output_tokens"] += o_tok
                    self.stats["thoughts_tokens"] += th_tok
                    self.stats["est_cost_usd"] = round(self.stats["est_cost_usd"] + inc_cost, 6)
                    if valid:
                        self._cache[key] = rec
                        with self.cache_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    else:
                        self._record_error_jsonl({**rec, "attempt": attempt + 1})
                if valid:
                    return rec
                last_rec = rec
                if finish_reason.upper() in ("LENGTH", "MAX_TOKENS"):
                    break
                if attempt + 1 < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
            except urllib.error.HTTPError as e:
                body_snip = e.read().decode("utf-8", errors="replace")[:320]
                last_err = f"HTTP {e.code}: {body_snip}"
                if e.code == 400:
                    break
                wait = (2.0 ** attempt) + (1.5 if e.code == 429 else 0.5)
                time.sleep(wait)
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:240]}"
                time.sleep(1.5 * (attempt + 1))

        with self._lock:
            self.stats["errors"] += 1
            if last_rec is None:
                err_rec = {
                    "cache_key": key,
                    "task_id": req.task_id,
                    "rep_idx": req.rep_idx,
                    "model": self.model,
                    "ok": False,
                    "parsed": None,
                    "raw_text": "",
                    "reasoning_text": "",
                    "finish_reason": "",
                    "request_params": None,
                    "raw_response": None,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "output_tokens": 0,
                    "thoughts_tokens": 0,
                    "batch_api": False,
                    "latency_s": 0.0,
                    "error": last_err,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                self._record_error_jsonl(err_rec)
                return err_rec
        return last_rec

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
                        f"calls={self.stats['api_calls']}, th_tok={self.stats['thoughts_tokens']}, "
                        f"est=${self.stats['est_cost_usd']:.4f}, {time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
        return [r for r in results if r is not None]

    def submit_batch_api(
        self,
        requests: List[LLMRequest],
        display_name: str = "menullm_batch",
    ) -> Tuple[str, List[Tuple[int, str, LLMRequest]]]:
        """仅将未命中本地缓存的请求提交至 Gemini 官方 Batch API（5 折异步批处理），返回 (batch_name, pending_items)。"""
        if self.base_url:
            raise RuntimeError("Batch API requires native Gemini Developer API (base_url must be empty).")
        pending: List[Tuple[int, str, LLMRequest]] = []
        seen_keys: Dict[str, int] = {}
        for idx, req in enumerate(requests):
            key = self._make_key(req)
            if key in self._cache or key in seen_keys:
                continue
            seen_keys[key] = idx
            pending.append((idx, key, req))

        if not pending:
            return "", []

        inline_items = [
            {
                "request": self._build_gemini_request_body(req),
                "metadata": {"key": key, "task_id": req.task_id, "rep_idx": req.rep_idx},
            }
            for _, key, req in pending
        ]
        payload = {
            "batch": {
                "displayName": display_name,
                "inputConfig": {"requests": {"requests": inline_items}},
            }
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:batchGenerateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        op = self._http_json_with_retry(
            url,
            headers=headers,
            data=json.dumps(payload).encode("utf-8"),
            timeout=max(self.timeout, 180),
            retries=5,
            allow_post_send_retry=False,
        )
        batch_name = str(op.get("name", ""))
        if not batch_name:
            raise RuntimeError(f"Batch submit did not return job name: {str(op)[:300]}")
        return batch_name, pending

    def poll_batch_api(self, batch_name: str) -> Dict[str, Any]:
        """查询 Gemini Batch API 异步任务状态（GET /v1beta/{batch_name}），内置代理断线退避重试。"""
        url = f"https://generativelanguage.googleapis.com/v1beta/{batch_name}"
        headers = {"x-goog-api-key": self.api_key}
        return self._http_json_with_retry(
            url,
            headers=headers,
            data=None,
            timeout=max(self.timeout, 180),
            retries=5,
        )

    def ingest_batch_api_result(
        self,
        op_data: Dict[str, Any],
        pending: List[Tuple[int, str, LLMRequest]],
        validator: Optional[Callable[[Dict[str, Any]], bool]] = None,
        batch_name: str = "",
        validators_by_key: Optional[Dict[str, Callable[[Dict[str, Any]], bool]]] = None,
    ) -> Tuple[int, int]:
        """解析已完成的 Batch API 响应，无损保存原始 op、完整 raw_response 与思考过程，按 5 折增量核算费用。"""
        self.batch_raw_dir.mkdir(parents=True, exist_ok=True)
        raw_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", batch_name or str(op_data.get("name") or f"batch_{int(time.time())}"))
        raw_op_path = self.batch_raw_dir / f"{raw_id}.json"
        raw_op_path.write_text(json.dumps(op_data, ensure_ascii=False, indent=2), encoding="utf-8")

        resp_root = op_data.get("response") or {}
        if resp_root.get("responsesFile") and not resp_root.get("inlinedResponses"):
            raise RuntimeError(
                f"Batch job returned file-based responses ({resp_root['responsesFile']}); "
                f"raw operation metadata saved to {raw_op_path}"
            )
        inl_box = resp_root.get("inlinedResponses") or {}
        if isinstance(inl_box, dict):
            items = inl_box.get("inlinedResponses") or []
        elif isinstance(inl_box, list):
            items = inl_box
        else:
            items = []

        by_key = {key: req for _, key, req in pending}
        ok_cnt, err_cnt = 0, 0
        for pos, item in enumerate(items):
            meta = item.get("metadata") or {}
            key = str(meta.get("key", ""))
            if key in by_key:
                req = by_key[key]
            elif (not key) and len(pending) == len(items) and pos < len(pending):
                _, key, req = pending[pos]
            else:
                continue

            req_body = self._build_gemini_request_body(req)
            if "error" in item and item["error"]:
                err_cnt += 1
                err_rec = {
                    "cache_key": key,
                    "task_id": req.task_id,
                    "rep_idx": req.rep_idx,
                    "model": self.model,
                    "ok": False,
                    "parsed": None,
                    "raw_text": "",
                    "reasoning_text": "",
                    "finish_reason": "",
                    "request_params": req_body.get("generationConfig"),
                    "raw_response": item,
                    "item_metadata": meta,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "output_tokens": 0,
                    "thoughts_tokens": 0,
                    "batch_api": True,
                    "batch_name": batch_name,
                    "latency_s": 0.0,
                    "error": f"Batch item error: {str(item['error'])[:240]}",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                with self._lock:
                    self.stats["errors"] += 1
                    self._record_error_jsonl(err_rec)
                continue

            gen_resp = item.get("response") or {}
            try:
                (
                    raw_text,
                    p_tok,
                    o_tok,
                    th_tok,
                    cache_tok,
                    reasoning_text,
                    finish_reason,
                    req_params,
                    raw_response,
                ) = self._parse_gemini_candidate_response(gen_resp, req, req_body)
                parsed = extract_json_object(raw_text)
                item_val = (validators_by_key.get(key) if validators_by_key else None) or validator
                valid = (parsed is not None) and (item_val(parsed) if item_val else True)
                last_err = "" if valid else f"Invalid JSON schema/consistency (finish_reason={finish_reason}): {raw_text[:180]}"
            except Exception as exc:
                raw_text, p_tok, o_tok, th_tok, cache_tok = "", 0, 0, 0, 0
                reasoning_text, finish_reason = "", ""
                req_params, raw_response = req_body.get("generationConfig"), gen_resp
                parsed, valid, last_err = None, False, f"{type(exc).__name__}: {str(exc)[:200]}"

            rec = {
                "cache_key": key,
                "task_id": req.task_id,
                "rep_idx": req.rep_idx,
                "model": self.model,
                "ok": bool(valid),
                "parsed": parsed,
                "raw_text": raw_text,
                "reasoning_text": reasoning_text,
                "finish_reason": finish_reason,
                "request_params": req_params,
                "raw_response": raw_response,
                "item_metadata": meta,
                "prompt_tokens": p_tok,
                "cached_tokens": cache_tok,
                "output_tokens": o_tok,
                "thoughts_tokens": th_tok,
                "batch_api": True,
                "batch_name": batch_name,
                "latency_s": 0.0,
                "error": last_err,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            inc_cost = self._estimate_cost_usd(p_tok, cache_tok, o_tok, th_tok, batch_discount=0.5)
            with self._lock:
                self.stats["api_calls"] += 1
                self.stats["prompt_tokens"] += p_tok
                self.stats["cached_tokens"] += cache_tok
                self.stats["output_tokens"] += o_tok
                self.stats["thoughts_tokens"] += th_tok
                self.stats["est_cost_usd"] = round(self.stats["est_cost_usd"] + inc_cost, 6)
                if valid:
                    ok_cnt += 1
                    self._cache[key] = rec
                    with self.cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    err_cnt += 1
                    self.stats["errors"] += 1
                    self._record_error_jsonl(rec)
        return ok_cnt, err_cnt

    def run_batch_api(
        self,
        requests: List[LLMRequest],
        validator: Optional[Callable[[Dict[str, Any]], bool]] = None,
        display_name: str = "menullm_batch",
        poll_interval_s: float = 15.0,
        max_wait_s: float = 7200.0,
        chunk_size: int = 300,
        max_backfill_direct: int = 10,
        validators_by_key: Optional[Dict[str, Callable[[Dict[str, Any]], bool]]] = None,
    ) -> List[Dict[str, Any]]:
        """完整执行 Gemini Batch API（5 折）；若为 DeepSeek 等 OpenAI 兼容模型，自动转用高并发直连。"""
        if self.provider != "gemini":
            return self.run_batch(
                requests,
                validator=validator,
                max_workers=24,
                progress_label=display_name or self.model,
            )
        # Filter uncached unique requests
        uncached_reqs: List[LLMRequest] = []
        req_by_key: Dict[str, LLMRequest] = {}
        seen: set = set()
        for req in requests:
            key = self._make_key(req)
            req_by_key[key] = req
            if key not in self._cache and key not in seen:
                seen.add(key)
                uncached_reqs.append(req)

        if uncached_reqs:
            job_record_path = self.cache_path.with_suffix(".batch_jobs.json")
            raw_saved: Dict[str, Any] = (
                json.loads(job_record_path.read_text(encoding="utf-8"))
                if job_record_path.exists()
                else {}
            )
            # Normalize saved_jobs entries to {"batch_name": str, "keys": List[str]} (backward-compatible)
            saved_jobs: Dict[str, Dict[str, Any]] = {}
            for sig, entry in raw_saved.items():
                if isinstance(entry, str):
                    saved_jobs[sig] = {"batch_name": entry, "keys": []}
                elif isinstance(entry, dict) and entry.get("batch_name"):
                    saved_jobs[sig] = {"batch_name": str(entry["batch_name"]), "keys": list(entry.get("keys") or [])}

            term_fail_states = (
                "JOB_STATE_FAILED", "BATCH_STATE_FAILED",
                "JOB_STATE_CANCELLED", "BATCH_STATE_CANCELLED",
                "JOB_STATE_EXPIRED", "BATCH_STATE_EXPIRED",
            )
            term_ok_states = ("JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED")

            def _poll_and_ingest(
                sig_key: str,
                b_name: str,
                pend_list: List[Tuple[int, str, LLMRequest]],
                tag: str,
                pop_on_done: bool = True,
            ) -> None:
                t0 = time.perf_counter()
                while True:
                    try:
                        op = self.poll_batch_api(b_name)
                    except (urllib.error.URLError, http.client.HTTPException, json.JSONDecodeError, OSError, TimeoutError) as poll_exc:
                        if time.perf_counter() - t0 > max_wait_s:
                            raise TimeoutError(f"Batch job {b_name} poll failed after {max_wait_s:.0f}s: {poll_exc}") from poll_exc
                        print(
                            f"  [BatchAPI {tag}] transient poll error ({type(poll_exc).__name__}), retrying in {poll_interval_s:.0f}s...",
                            flush=True,
                        )
                        time.sleep(poll_interval_s)
                        continue
                    done = bool(op.get("done", False))
                    meta = op.get("metadata") or {}
                    state = str(meta.get("state") or op.get("state") or "UNKNOWN")
                    bstats = meta.get("batchStats") or {}
                    if done or state in term_ok_states or state in term_fail_states:
                        if state in term_fail_states:
                            # Pop dead job BEFORE raising so retries never get stuck in a dead-job loop
                            saved_jobs.pop(sig_key, None)
                            job_record_path.write_text(json.dumps(saved_jobs, indent=2), encoding="utf-8")
                            raise RuntimeError(f"Batch job {b_name} ended with {state}: {str(op)[:400]}")
                        ok_c, err_c = self.ingest_batch_api_result(
                            op, pend_list, validator=validator, batch_name=b_name, validators_by_key=validators_by_key
                        )
                        print(
                            f"  [BatchAPI {tag}] {state} in {time.perf_counter() - t0:.1f}s | "
                            f"ok={ok_c}, err={err_c}, th_tok={self.stats['thoughts_tokens']}, "
                            f"est_batch=${self.stats['est_cost_usd']:.4f}",
                            flush=True,
                        )
                        if pop_on_done:
                            saved_jobs.pop(sig_key, None)
                            job_record_path.write_text(json.dumps(saved_jobs, indent=2), encoding="utf-8")
                        break
                    if time.perf_counter() - t0 > max_wait_s:
                        raise TimeoutError(f"Batch job {b_name} still {state} after {max_wait_s:.0f}s (saved for resume)")
                    print(
                        f"  [BatchAPI {tag}] {state} ({time.perf_counter() - t0:.0f}s) stats={bstats}",
                        flush=True,
                    )
                    time.sleep(poll_interval_s)

            # Anti-double-billing recovery: resume any previously submitted in-flight job whose keys overlap uncached_reqs
            uncached_key_set = {self._make_key(r) for r in uncached_reqs}
            for sig_k, entry in list(saved_jobs.items()):
                all_entry_keys = list(entry.get("keys", []))
                job_keys = [k for k in all_entry_keys if k in req_by_key]
                if job_keys and any(k in uncached_key_set for k in job_keys):
                    pend_rec = [(idx, k, req_by_key[k]) for idx, k in enumerate(job_keys)]
                    full_cover = (not all_entry_keys) or set(all_entry_keys).issubset(req_by_key)
                    print(
                        f"  [BatchAPI resume] Recovering overlapping in-flight job {entry['batch_name']} "
                        f"({len(pend_rec)}/{len(all_entry_keys)} reqs, pop={full_cover})",
                        flush=True,
                    )
                    _poll_and_ingest(sig_k, entry["batch_name"], pend_rec, "resume", pop_on_done=full_cover)

            # Re-filter remaining uncached requests after any recovered in-flight jobs
            uncached_reqs = [r for r in uncached_reqs if self._make_key(r) not in self._cache]
            n_chunks = (len(uncached_reqs) + chunk_size - 1) // chunk_size
            for ci in range(n_chunks):
                sub_reqs = uncached_reqs[ci * chunk_size : (ci + 1) * chunk_size]
                sub_keys = [self._make_key(r) for r in sub_reqs]
                chunk_sig = hashlib.sha256("|".join(sub_keys).encode("utf-8")).hexdigest()[:16]
                pending = [(i, sub_keys[i], sub_reqs[i]) for i in range(len(sub_reqs))]
                entry = saved_jobs.get(chunk_sig)
                batch_name = entry["batch_name"] if entry else ""
                if not batch_name:
                    batch_name, pending = self.submit_batch_api(
                        sub_reqs, display_name=f"{display_name}_c{ci + 1}of{n_chunks}"
                    )
                    if not batch_name:
                        continue
                    saved_jobs[chunk_sig] = {"batch_name": batch_name, "keys": sub_keys}
                    job_record_path.write_text(json.dumps(saved_jobs, indent=2), encoding="utf-8")
                    print(
                        f"  [BatchAPI {ci + 1}/{n_chunks}] Submitted {len(pending)} requests -> {batch_name}",
                        flush=True,
                    )
                else:
                    print(
                        f"  [BatchAPI {ci + 1}/{n_chunks}] Resuming existing job {batch_name} ({len(pending)} reqs)",
                        flush=True,
                    )
                _poll_and_ingest(chunk_sig, batch_name, pending, f"{ci + 1}/{n_chunks}")

            # Optional direct backfill circuit breaker for rare batch item failures
            missing_reqs = [r for r in uncached_reqs if self._make_key(r) not in self._cache]
            if missing_reqs:
                if max_backfill_direct <= 0:
                    print(
                        f"  [BatchAPI] {len(missing_reqs)} item(s) missing after batch; "
                        f"direct backfill disabled (max_backfill_direct=0).",
                        flush=True,
                    )
                elif len(missing_reqs) > max_backfill_direct:
                    raise RuntimeError(
                        f"Batch API circuit breaker tripped: {len(missing_reqs)} missing items exceed "
                        f"max_backfill_direct={max_backfill_direct}. Inspect {self.errors_path} before retrying."
                    )
                else:
                    print(
                        f"  [BatchAPI] Backfilling {len(missing_reqs)} missing item(s) via direct API...",
                        flush=True,
                    )
                    self.run_batch(
                        missing_reqs,
                        validator=validator,
                        max_workers=min(4, len(missing_reqs)),
                        progress_label=f"{display_name}-backfill",
                    )

        # Assemble final results in request order from cache
        out: List[Dict[str, Any]] = []
        for req in requests:
            key = self._make_key(req)
            cached = self._cache.get(key)
            if cached is not None:
                if key not in seen:
                    self.stats["cache_hits"] += 1
                out.append({**cached, "task_id": req.task_id, "rep_idx": req.rep_idx})
            else:
                out.append(
                    {
                        "cache_key": key,
                        "task_id": req.task_id,
                        "rep_idx": req.rep_idx,
                        "model": self.model,
                        "ok": False,
                        "parsed": None,
                        "raw_text": "",
                        "reasoning_text": "",
                        "finish_reason": "",
                        "request_params": None,
                        "raw_response": None,
                        "error": "Missing after batch run",
                    }
                )
        return out
