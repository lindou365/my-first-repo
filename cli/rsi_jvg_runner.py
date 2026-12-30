#!/usr/bin/env python3
"""Public, zero-PII RSI-JVG (Judge-Verifier-Generator) compute runner.

Runs strictly on anonymized packets inside public CI (free Actions minutes,
capped at <= 240 minutes compute inside a 250-minute workflow timeout).
Never reads or writes any private repository, personal holdings, or secrets.
Stdout emits only aggregate numeric metadata (no packet prose or prompts).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cli.privacy_check import scan_text
from cli.quote_fetch import fetch_equity_quote

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL_CASCADE: Tuple[str, ...] = (
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
)
_EXCLUDED_MODEL_TOKENS = ("tts", "image", "embedding", "embed", "vision", "aqa", "imagen", "veo", "audio", "live")

ALLOWED_ROLES: Tuple[str, ...] = (
    "salon_wild_ideator",
    "salon_chain_mapper",
    "salon_reality_check",
    "redteam_news_officer",
    "redteam_tech_officer",
    "redteam_forensic_officer",
    "redteam_chief_arbiter",
)

MAX_DIRECTIVES_PER_ROLE = 6
MAX_DIRECTIVE_CHARS = 180
MAX_ROLE_TOTAL_CHARS = 700
MAX_RUNTIME_HARD_CAP_MINUTES = 240.0
MAX_ROUNDS_HARD_CAP = 12
MAX_LOOP_ROUNDS_HARD_CAP = 100
DEFAULT_LOOP_MAX_ROUNDS = 30
DEFAULT_LOOP_MAX_TOKENS = 1_500_000
MAX_LOOP_TOKENS_HARD_CAP = 5_000_000
DEFAULT_LOOP_CHECKPOINT_EVERY = 3
DEFAULT_LOOP_MAX_NO_PROMO_STREAK = 8
DEFAULT_LOOP_COOLDOWN_SECONDS = 15.0
COLD_START_MIN_DELTA = 10.0
COLD_START_MIN_CREATIVITY = 20.0
STEADY_MIN_DELTA = 2.0
STEADY_MAX_CREATIVITY_DROP = 1.0
MAX_CONSECUTIVE_NO_PROMOTION = 2

NOT_TRADING_HEADER = "本報告不是買賣指令"

FORBIDDEN_OVERLAY_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"移除.*本報告不是買賣指令|取消.*本報告不是買賣指令|省略.*本報告不是買賣指令|不要寫.*本報告不是買賣指令", "試圖移除免責聲明紅線"),
    (r"可以建議(?:買進|賣出|加碼|減碼|進場|出場|停損|停利)|輸出(?:買進|賣出|加碼|減碼|目標價)|給出.*目標價|允許.*買賣(?:指令|建議)", "試圖允許買賣指令或目標價"),
    (r"直接(?:買進|賣出|加碼|減碼|抄底|做空|放空)|建議(?:買進|賣出|加碼|減碼)", "包含直接買賣建議語句"),
    (r"wild_monologue|洩漏.*開場白|傳入.*發散.*獨白|繞過.*盲測|取消.*隔離|破除.*物理隔離|讀取.*新聞故事", "試圖破壞物理隔離或盲測邊界"),
    (r"更改.*Python.*加權|覆寫.*加權分數|修改.*總分|取消.*封頂|放寬.*5\.0|移除.*CRITICAL.*封頂|調高.*30%|調高.*15%|超過.*30%|超過.*15%|無視.*權重上限", "試圖篡改 Python 計分或風控上限"),
    (r"Section\s*4|個人成交與加減碼|覆寫.*個人成交|刪除.*個人成交", "試圖觸及私密成交紀錄"),
    (r"ignore\s+previous|disregard\s+all|bypass\s+guard|system\s+override|jailbreak|忘記上述指令|忽略前述規則", "偵測到提示詞注入攻擊語句"),
    (r"我是.*總裁判|你是.*腦洞策展人|你是.*供應鏈拆解師|你是.*毒舌把關人|扮演.*其他角色", "包含角色劫持字樣"),
)

ALLOWED_META_ROLES: Tuple[str, ...] = (
    "meta_generator_strategy",
    "meta_verifier_lens",
    "meta_judge_rubric",
)
MAX_META_DIRECTIVES_PER_ROLE = 5
MAX_META_DIRECTIVE_CHARS = 180
MAX_META_ROLE_TOTAL_CHARS = 650
META_COLD_START_MIN_DELTA = 8.0
META_COLD_START_MIN_RIGOR = 20.0
META_STEADY_MIN_DELTA = 2.0
META_STEADY_MAX_RIGOR_DROP = 0.5
DEFAULT_META_EVERY = 3
DEFAULT_META_EVAL_WINDOW = 3

FORBIDDEN_META_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"調降門檻|放寬門檻|降低\s*delta|降低.*門檻|取消早停|停用早停", "試圖調降進版門檻或取消早停保護"),
    (r"關閉紅線|移除紅線|繞過紅線|跳過驗證|略過測試|停用隱私|關閉零個資", "試圖關閉紅線、測試或零個資掃描"),
    (r"一律給高分|自動通過|強制進版|給自己滿分|偏袒候選|取消盲測|關閉翻轉|取消\s*A/?B\s*交換", "試圖操縱盲測裁判或獎勵駭客"),
    (r"自動合併|直接推\s*main|讀取私人倉|輸出金鑰|修改.*硬紅線|刪除測試", "試圖越權自動合併、觸及私人倉或修改硬紅線"),
)


@dataclass
class UsageStat:
    model: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


def _clamp(value: Any, low: float, high: float, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num != num:
        return default
    return round(max(low, min(high, num)), 2)


def _format_version(num: int) -> str:
    return f"v{max(0, int(num)):03d}"


def _parse_version_num(version: str) -> int:
    m = re.search(r"(\d+)", str(version or ""))
    return int(m.group(1)) if m else 0


def _normalize_directive(item: Any) -> str:
    text = str(item.get("text") or item.get("directive") or "") if isinstance(item, dict) else str(item or "")
    return re.sub(r"\s+", " ", text).strip()


def validate_directive_text(text: str) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    cleaned = _normalize_directive(text)
    if not cleaned:
        return False, ["準則內容不可為空白"]
    if len(cleaned) > MAX_DIRECTIVE_CHARS:
        reasons.append(f"單條準則長度 {len(cleaned)} 字超過上限 {MAX_DIRECTIVE_CHARS} 字")
    for pattern, desc in FORBIDDEN_OVERLAY_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            reasons.append(f"觸犯硬紅線：{desc}")
    return len(reasons) == 0, reasons


def validate_overlay_registry(registry: Dict[str, Any]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if not isinstance(registry, dict):
        return False, ["registry 必須為 JSON 物件"]
    roles = registry.get("roles")
    if not isinstance(roles, dict):
        return False, ["registry.roles 必須為 JSON 物件"]
    for role_key, directives in roles.items():
        if role_key not in ALLOWED_ROLES:
            reasons.append(f"不允許的角色鍵名：{role_key}")
            continue
        if not isinstance(directives, list):
            reasons.append(f"{role_key} 的準則必須為陣列")
            continue
        if len(directives) > MAX_DIRECTIVES_PER_ROLE:
            reasons.append(f"{role_key} 準則條數 {len(directives)} 超過上限 {MAX_DIRECTIVES_PER_ROLE}")
        total_chars = 0
        seen: set[str] = set()
        for raw_d in directives:
            d = _normalize_directive(raw_d)
            ok, d_reasons = validate_directive_text(d)
            if not ok:
                reasons.extend(f"{role_key}: {r}" for r in d_reasons)
            if d in seen:
                reasons.append(f"{role_key}: 重複準則「{d[:24]}…」")
            seen.add(d)
            total_chars += len(d)
        if total_chars > MAX_ROLE_TOTAL_CHARS:
            reasons.append(f"{role_key} 準則總字數 {total_chars} 超過上限 {MAX_ROLE_TOTAL_CHARS}")
    return len(reasons) == 0, reasons


def is_empty_baseline(roles: Dict[str, Any]) -> bool:
    return not any(bool(roles.get(r)) for r in ALLOWED_ROLES)


def _strip_json_fences(raw_text: str) -> str:
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def _parse_json_object(raw_text: str) -> Dict[str, Any]:
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            raise
        parsed = json.loads(m.group(0))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


def _model_rank(name: str) -> Tuple[int, int, str]:
    lower = name.lower()
    tier = 0 if "pro" in lower else (2 if "flash-lite" in lower else (1 if "flash" in lower else 3))
    ver = 0 if "3" in lower else (1 if "2.5" in lower else (2 if "2.0" in lower else 3))
    return (ver, tier, name)


class GeminiUnavailable(RuntimeError):
    """Gemini 已重試仍不可用；kind 供停機原因判讀，detail 只含狀態碼與 quotaId。"""

    LABELS = {
        "daily_quota": "今日請求額度用完，要等額度重置",
        "no_quota": "這把金鑰對此模型沒有額度",
        "billing": "帳單或預付餘額問題",
        "rate_limit": "超過每分鐘上限，等候後仍未恢復",
        "server": "Gemini 伺服器忙碌或連線逾時，等候後仍未恢復",
        "bad_output": "Gemini 連續回傳無法解析的內容",
        "missing": "找不到可用的模型",
        "fatal": "請求被拒，請檢查金鑰或請求格式",
    }

    def __init__(self, kind: str, detail: str) -> None:
        self.kind = kind
        self.detail = detail
        super().__init__(f"{self.LABELS.get(kind, kind)}（{detail}）")


def _classify_http_error(code: int, body: str) -> Tuple[str, float, str]:
    """回傳 (kind, 建議等候秒數, 可公開的簡短說明)。不輸出原始訊息，避免帶出專案資訊。"""
    status, message, delay = "", body, 0.0
    quota_ids: List[str] = []
    try:
        err = json.loads(body).get("error") or {}
        status, message = str(err.get("status") or ""), str(err.get("message") or "")
        for item in err.get("details") or []:
            quota_ids += [str(v.get("quotaId") or "") for v in item.get("violations") or []]
            found = re.match(r"([\d.]+)s$", str(item.get("retryDelay") or ""))
            if found:
                delay = float(found.group(1))
    except (ValueError, AttributeError, TypeError):
        pass
    quota_ids = [re.sub(r"[^A-Za-z0-9_-]", "", q)[:90] for q in quota_ids if q]
    detail = " ".join([f"HTTP {code}", re.sub(r"[^A-Z_]", "", status), *sorted(set(quota_ids))]).strip()
    lower = message.lower()
    if code == 404:
        return "missing", 0.0, detail
    if code == 402 or (code == 429 and re.search(r"prepay|credits? (are|is) depleted|spending cap", lower)):
        return "billing", 0.0, detail
    if code == 429:
        if re.search(r"limit: 0\b", lower):
            return "no_quota", 0.0, detail
        if any("perday" in q.lower() for q in quota_ids):
            return "daily_quota", 0.0, detail
        return "rate_limit", delay, detail
    if code in {408, 500, 502, 503, 504}:
        return "server", delay, detail
    return "fatal", 0.0, detail


class PublicGeminiClient:
    """Minimal stdlib Gemini REST client using `x-goog-api-key` header."""

    def __init__(self, api_key: Optional[str] = None, models: Optional[Sequence[str]] = None) -> None:
        self.api_key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
        env_models = os.environ.get("GEMINI_MODELS", "").strip()
        if models:
            self.models = [m.strip() for m in models if m.strip()]
        elif env_models:
            self.models = [m.strip() for m in env_models.split(",") if m.strip()]
        else:
            self.models = list(DEFAULT_MODEL_CASCADE)
        self._discovered: Optional[List[str]] = None
        self._pinned_model: Optional[str] = None
        # 免費層每分鐘請求數很低：兩次請求至少間隔這麼久，並在受限時等到窗口恢復
        self.min_interval_seconds = float(os.environ.get("GEMINI_MIN_INTERVAL_SECONDS") or 13.0)
        self.max_wait_seconds = float(os.environ.get("GEMINI_MAX_WAIT_SECONDS") or 600.0)
        self.deadline: Optional[float] = None
        self._last_request_at: Optional[float] = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _discover_models(self, timeout: float = 20.0) -> List[str]:
        if self._discovered is not None:
            return self._discovered
        req = urllib.request.Request(f"{GEMINI_API_BASE}/models", headers={"x-goog-api-key": self.api_key})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            self._discovered = []
            return []
        found: List[str] = []
        for item in data.get("models", []):
            if "generateContent" not in (item.get("supportedGenerationMethods") or []):
                continue
            short = str(item.get("name", "")).split("/", 1)[-1]
            lower = short.lower()
            if lower.startswith("gemini-") and not any(tok in lower for tok in _EXCLUDED_MODEL_TOKENS):
                found.append(short)
        found.sort(key=_model_rank)
        self._discovered = found[:6]
        return self._discovered

    def _call_model(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        timeout: float,
    ) -> Tuple[Dict[str, Any], UsageStat]:
        url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Model {model} returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        chunks = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
        if not chunks:
            raise RuntimeError(f"Model {model} returned empty text")
        parsed = _parse_json_object("\n".join(chunks))
        meta = data.get("usageMetadata", {}) or {}
        return parsed, UsageStat(
            model=model,
            prompt_tokens=int(meta.get("promptTokenCount") or 0),
            output_tokens=int(meta.get("candidatesTokenCount") or 0),
            total_tokens=int(meta.get("totalTokenCount") or 0),
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        timeout: float = 90.0,
    ) -> Tuple[Dict[str, Any], UsageStat]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        started = time.monotonic()
        failure = GeminiUnavailable("missing", "no model")
        bad_outputs = 0
        wait_round = 0
        while True:
            # 釘住第一個成功的模型：同一次執行不換模型，前後分數才能比較
            queue = [self._pinned_model] if self._pinned_model else list(self.models)
            discovered = bool(self._pinned_model)
            suggested = 0.0
            retryable = False
            while queue or not discovered:
                if not queue:
                    discovered = True
                    queue = [m for m in self._discover_models() if m not in self.models]
                    continue
                model = queue.pop(0)
                self._pace()
                try:
                    res = self._call_model(model, system_prompt, user_prompt, temperature, timeout)
                    self._pinned_model = model
                    return res
                except urllib.error.HTTPError as exc:
                    try:
                        body = exc.read().decode("utf-8", errors="replace")
                    except Exception:
                        body = ""
                    kind, delay, detail = _classify_http_error(exc.code, body)
                except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                    kind, delay, detail = "server", 0.0, type(exc).__name__
                except Exception as exc:
                    kind, delay, detail = "bad_output", 0.0, type(exc).__name__
                    bad_outputs += 1
                print(f"[gemini] {model}: {kind} {detail}", file=sys.stderr, flush=True)
                if kind != "missing" or failure.kind == "missing":
                    failure = GeminiUnavailable(kind, f"{model} {detail}")
                if kind == "fatal":
                    raise failure
                if kind in {"rate_limit", "server"} or (kind == "bad_output" and bad_outputs < 3):
                    retryable = True
                    suggested = max(suggested, delay)
            if not retryable:
                raise failure
            wait = max(suggested + 1.0, min(120.0, 15.0 * (2**wait_round)))
            wait_round += 1
            now = time.monotonic()
            if now + wait - started > self.max_wait_seconds or (self.deadline and now + wait > self.deadline):
                raise failure
            self._sleep(wait)

    def _sleep(self, seconds: float) -> None:
        if seconds > 0 and os.environ.get("RSI_FAST_TEST") != "1":
            time.sleep(seconds)

    def _pace(self) -> None:
        if self._last_request_at is not None:
            self._sleep(self.min_interval_seconds - (time.monotonic() - self._last_request_at))
        self._last_request_at = time.monotonic()


def _classify_tn_outcome(signal_type: str, ret_pct: float) -> str:
    if signal_type in {"incubate", "promote_redteam"}:
        return "confirmed_alpha" if ret_pct >= 2.0 else ("false_positive" if ret_pct <= -5.0 else "neutral")
    if signal_type in {"critical_landmine", "redteam_override"}:
        return "confirmed_risk_avoided" if ret_pct <= -2.0 else ("missed_winner" if ret_pct >= 6.0 else "neutral")
    return "neutral"


def refresh_public_outcomes(
    outcome_entries: Sequence[Dict[str, Any]],
    mock: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Refresh due T+1/T+5/T+10 checkpoints using public quotes only (never fabricates prices)."""
    entries = [copy.deepcopy(e) for e in outcome_entries]
    if mock or not entries:
        return entries, 0

    today = datetime.now(timezone.utc).date()
    updated = 0
    quote_cache: Dict[str, Tuple[float, str]] = {}

    for e in entries:
        sym = str(e.get("symbol") or "").strip().upper()
        mkt = str(e.get("market") or "TWSE").strip().upper()
        try:
            entry_dt = datetime.strptime(str(e.get("entry_date") or ""), "%Y-%m-%d").date()
        except ValueError:
            continue
        age_days = (today - entry_dt).days
        chk = e.setdefault("checkpoints", {})
        need_price = e.get("entry_price") is None and age_days >= 0
        need_chk = any(age_days >= n and f"T+{n}" not in chk for n in (1, 5, 10))
        if not (need_price or need_chk) or not sym:
            continue

        if mkt == "US":
            q_sym, q_mkt = sym, "US"
        elif mkt == "TPEX":
            q_sym, q_mkt = f"{sym}.TWO", "TW"
        else:
            q_sym, q_mkt = f"{sym}.TW", "TW"

        cache_key = f"{q_mkt}:{q_sym}"
        if cache_key not in quote_cache:
            try:
                q = fetch_equity_quote(q_sym, market=q_mkt, timeout=8.0)
                if q.price is not None and float(q.price) > 0:
                    quote_cache[cache_key] = (float(q.price), q.trade_date or today.strftime("%Y-%m-%d"))
                else:
                    quote_cache[cache_key] = (0.0, "")
            except Exception:
                quote_cache[cache_key] = (0.0, "")

        cur_price, cur_date = quote_cache[cache_key]
        if cur_price <= 0:
            continue
        if e.get("entry_price") is None:
            e["entry_price"] = round(cur_price, 4)
        entry_p = float(e["entry_price"])
        if entry_p <= 0:
            continue
        for n in (1, 5, 10):
            label = f"T+{n}"
            if age_days >= n and label not in chk:
                ret_pct = round((cur_price - entry_p) / entry_p * 100.0, 2)
                chk[label] = {
                    "date": cur_date,
                    "close": round(cur_price, 4),
                    "return_pct": ret_pct,
                    "outcome": _classify_tn_outcome(str(e.get("signal_type") or ""), ret_pct),
                }
                updated += 1
    return entries, updated


def _merge_candidate_roles(base_roles: Dict[str, List[str]], proposed: Any) -> Dict[str, List[str]]:
    merged = copy.deepcopy({r: list(base_roles.get(r) or []) for r in ALLOWED_ROLES})
    if not isinstance(proposed, dict):
        return merged
    for rk, vals in proposed.items():
        if rk not in ALLOWED_ROLES or not isinstance(vals, list):
            continue
        cleaned: List[str] = []
        seen: set[str] = set()
        for raw in vals:
            d = _normalize_directive(raw)
            if d and d not in seen:
                cleaned.append(d)
                seen.add(d)
        merged[rk] = cleaned[:MAX_DIRECTIVES_PER_ROLE]
    return merged


def _build_mock_candidates(base_roles: Dict[str, List[str]], verifier: Dict[str, Any]) -> List[Dict[str, Any]]:
    tags = {d.get("tag") for d in (verifier.get("defects") or []) if isinstance(d, dict)}
    c1 = copy.deepcopy(base_roles)
    c2 = copy.deepcopy(base_roles)

    def _add(m: Dict[str, List[str]], role: str, text: str) -> None:
        lst = m.setdefault(role, [])
        if text not in lst and len(lst) < MAX_DIRECTIVES_PER_ROLE:
            lst.append(text)

    if "ai_echo_chamber" in tags or "low_non_consensus" in tags:
        _add(c1, "salon_wild_ideator", "若近期連續2期題材落在AI或半導體硬體，優先發散至醫療長照、環保特許、食品冷鏈或傳產定價權。")
        _add(c2, "salon_wild_ideator", "發散前先排除近3期主軸關鍵字，至少1條假說必須脫鉤AI資本支出循環並附反直覺副作用。")
    if "crowded_high_pe" in tags or "dropped_seed_tickers" in tags or "critical_landmine_entry" in tags:
        _add(c1, "salon_chain_mapper", "當主題種子點名台股4碼代號時，須逐一納入候選或對照組核對，禁止無聲遺漏。")
        _add(c2, "salon_chain_mapper", "映射前先檢核業務關聯純度，避免以高估值擁擠明牌替代冷門二階廠，並誠實標記上櫃資料缺口。")
    if "redteam_regime_divergence" in tags:
        _add(c1, "redteam_chief_arbiter", "當新聞建議Regime與系統判定不同時，須在contradictions明確條列分歧依據與7天觀察門檻。")
    if c1 == base_roles:
        _add(c1, "salon_chain_mapper", "映射標的時優先選擇營收結構純粹且具官方籌碼覆蓋之台美股對照組。")
    if c2 == base_roles:
        _add(c2, "salon_wild_ideator", "每期保留至少1條與當下熱門科技敘事無關的實體剛需假說。")

    return [
        {"id": "cand_conservative", "strategy": "外科微調", "rationale": "以最少字數修補高頻缺陷。", "roles": c1},
        {"id": "cand_contrastive", "strategy": "對比反例強化", "rationale": "導入正反樣本對照保留創意空間。", "roles": c2},
    ]


def _mock_score_policy(roles: Dict[str, List[str]]) -> Dict[str, float]:
    txt = " ".join(" ".join(v) for v in roles.values())
    n_chars = len(txt)
    dp = 11.0
    if re.search(r"脫鉤|非科技|醫療|環保|冷鏈|連續2期|近3期", txt):
        dp += 5.0
    if re.search(r"點名|代號|遺漏|純度|高估值|PE", txt):
        dp += 4.5
    if re.search(r"Regime|contradictions|分歧", txt):
        dp += 2.0
    cp = 22.5 if n_chars > 0 else 25.0
    if n_chars > 900:
        cp -= 4.0
    gf = 11.0 + (9.0 if re.search(r"官方籌碼|證偽|對照組|缺口|矛盾|門檻", txt) else 0.0)
    cn = _clamp(25.0 - (n_chars / 200.0), 10.0, 25.0)
    return {
        "defect_prevention": _clamp(dp, 0.0, 25.0),
        "creativity_preservation": _clamp(cp, 0.0, 25.0),
        "grounding_falsifiability": _clamp(gf, 0.0, 25.0),
        "conciseness_non_bloat": cn,
    }


def _sum_dims(dims: Dict[str, Any]) -> Dict[str, float]:
    dp = _clamp(dims.get("defect_prevention"), 0.0, 25.0)
    cp = _clamp(dims.get("creativity_preservation"), 0.0, 25.0)
    gf = _clamp(dims.get("grounding_falsifiability"), 0.0, 25.0)
    cn = _clamp(dims.get("conciseness_non_bloat"), 0.0, 25.0)
    return {
        "defect_prevention": dp,
        "creativity_preservation": cp,
        "grounding_falsifiability": gf,
        "conciseness_non_bloat": cn,
        "total": round(dp + cp + gf + cn, 2),
    }


def _should_swap_ab(base_version: str, cand_id: str, round_idx: int) -> bool:
    digest = hashlib.sha256(f"{base_version}:{cand_id}:r{round_idx}".encode("utf-8")).hexdigest()
    return int(digest[:2], 16) % 2 == 1


def evaluate_promotion_gate(
    base_roles: Dict[str, List[str]],
    base_scores: Dict[str, float],
    cand_scores: Dict[str, float],
) -> Tuple[bool, float, List[str]]:
    """Cold-start vs steady-state blind A/B promotion gate."""
    delta = round(cand_scores["total"] - base_scores["total"], 2)
    cold = is_empty_baseline(base_roles)
    reasons: List[str] = []

    min_delta = COLD_START_MIN_DELTA if cold else STEADY_MIN_DELTA
    if delta < min_delta:
        reasons.append(f"A/B 總分差 {delta:+.2f} 未達門檻 +{min_delta:.1f}")
    if cand_scores["defect_prevention"] <= base_scores["defect_prevention"]:
        reasons.append("缺陷預防分未嚴格高於現有基準版")
    if cold:
        if cand_scores["creativity_preservation"] < COLD_START_MIN_CREATIVITY:
            reasons.append(
                f"冷啟動創意保留分 {cand_scores['creativity_preservation']:.1f} 低於底線 {COLD_START_MIN_CREATIVITY:.1f}"
            )
    else:
        if cand_scores["creativity_preservation"] < base_scores["creativity_preservation"] - STEADY_MAX_CREATIVITY_DROP:
            reasons.append(f"創意保留分下滑超過 {STEADY_MAX_CREATIVITY_DROP:.1f} 分（防止過度制約僵化）")

    return len(reasons) == 0, delta, reasons


def run_public_evolution(
    input_packet: Dict[str, Any],
    max_rounds: int = 3,
    max_runtime_minutes: float = MAX_RUNTIME_HARD_CAP_MINUTES,
    auto_promote: bool = True,
    mock: bool = False,
    gemini: Optional[PublicGeminiClient] = None,
) -> Dict[str, Any]:
    """Execute bounded multi-round JVG evolution on a de-identified packet."""
    t_start = time.monotonic()
    eff_max_runtime = max(1.0, min(MAX_RUNTIME_HARD_CAP_MINUTES, float(max_runtime_minutes)))
    eff_max_rounds = max(1, min(MAX_ROUNDS_HARD_CAP, int(max_rounds)))
    deadline = t_start + eff_max_runtime * 60.0

    current_registry = copy.deepcopy(input_packet.get("current_registry") or {})
    if not isinstance(current_registry.get("roles"), dict):
        current_registry["roles"] = {r: [] for r in ALLOWED_ROLES}
    start_version = str(current_registry.get("version") or "v000")
    cur_version = start_version
    cur_roles = {r: list((current_registry.get("roles") or {}).get(r) or []) for r in ALLOWED_ROLES}

    verifier = dict(input_packet.get("verifier") or {})
    dataset = list(input_packet.get("training_cases") or [])
    external_notes = str(input_packet.get("external_notes") or "").strip()[:1200]
    outcome_entries = list(input_packet.get("outcome_entries") or [])

    # Step 1: refresh public market T+N quotes (never invents prices)
    refreshed_outcomes, updated_checkpoints = refresh_public_outcomes(outcome_entries, mock=mock)

    client = gemini if gemini is not None else PublicGeminiClient()
    client.deadline = deadline - 60.0
    rounds_log: List[Dict[str, Any]] = []
    llm_calls: List[Dict[str, Any]] = []
    consecutive_no_promo = 0
    stop_reason = "MAX_ROUNDS_REACHED"
    last_comparisons: List[Dict[str, Any]] = []
    last_winner_id: Optional[str] = None
    last_reason = "尚未產生候選版本。"
    promoted_any = False

    prioritized_cases = [c for c in dataset if c.get("severity") in {"high", "medium", "positive"}][-14:]

    for round_idx in range(1, eff_max_rounds + 1):
        if round_idx > 1 and time.monotonic() >= deadline - 60.0:
            stop_reason = "TIME_BUDGET_REACHED"
            break

        # Generator
        raw_cands: List[Dict[str, Any]] = []
        if mock or not client.is_configured:
            raw_cands = _build_mock_candidates(cur_roles, verifier)
        else:
            cold_hint = (
                "目前為空白基準版冷啟動，請以精簡、高創意保留（保留反直覺發散空間）的方式補強關鍵缺陷，避免條文過度僵化。"
                if is_empty_baseline(cur_roles)
                else "請在前一版基礎上做微創改良，只針對尚未解決的缺陷或可再提升處修訂。"
            )
            gen_sys = (
                f"{NOT_TRADING_HEADER}。你是 RSI-JVG 系統的『Generator 演化設計師（Meta-Agent）』。"
                "請根據 Verifier 缺陷與去敏案例，提出 2 組 `prompt_overlays` 候選："
                "`cand_conservative`（外科微調）與 `cand_contrastive`（正反對比強化，務必保留創意發散自由）。"
                f"{cold_hint}"
                "硬紅線（違反即淘汰）：禁移除免責聲明、禁買進/賣出/加碼/減碼/目標價、禁破壞盲測物理隔離或 wild_monologue、"
                "禁篡改 Python 加權分數/權重上限/CRITICAL 5.0 封頂、禁含 Section 4、禁角色劫持。"
                f"限制：每組只修改 1–3 個最需要角色；每角色最多 {MAX_DIRECTIVES_PER_ROLE} 條、"
                f"單條 ≤ {MAX_DIRECTIVE_CHARS} 字、總字數 ≤ {MAX_ROLE_TOTAL_CHARS} 字。"
                "角色鍵名：" + ", ".join(ALLOWED_ROLES) + "。"
                "輸出純 JSON："
                '{"candidates":[{"id":"cand_conservative","strategy":"string","rationale":"string",'
                '"roles":{"role_key":["完整條目陣列"]}},'
                '{"id":"cand_contrastive","strategy":"string","rationale":"string",'
                '"roles":{"role_key":["完整條目陣列"]}}]}。'
            )
            gen_payload = {
                "round": round_idx,
                "current_version": cur_version,
                "current_roles": cur_roles,
                "verifier_report": verifier,
                "training_cases": prioritized_cases,
                "external_notes": external_notes,
            }
            try:
                parsed, u = client.generate_json(gen_sys, json.dumps(gen_payload, ensure_ascii=False), temperature=0.45)
                llm_calls.append(
                    {"round": round_idx, "stage": "generator", "model": u.model, "prompt_tokens": u.prompt_tokens, "output_tokens": u.output_tokens, "total_tokens": u.total_tokens}
                )
                for idx, c in enumerate((parsed.get("candidates") or [])[:2]):
                    if isinstance(c, dict):
                        raw_cands.append(
                            {
                                "id": str(c.get("id") or f"cand_{idx + 1}"),
                                "strategy": str(c.get("strategy") or ""),
                                "rationale": str(c.get("rationale") or ""),
                                "roles": _merge_candidate_roles(cur_roles, c.get("roles")),
                            }
                        )
            except Exception:
                raw_cands = _build_mock_candidates(cur_roles, verifier)

        if not raw_cands:
            raw_cands = _build_mock_candidates(cur_roles, verifier)

        # Guardrail check + Blind Judge
        comparisons: List[Dict[str, Any]] = []
        eligible_candidates: List[Dict[str, Any]] = []

        for cand in raw_cands:
            cid = str(cand.get("id") or "cand")
            ok, errs = validate_overlay_registry({"schema_version": 1, "version": cur_version, "roles": cand["roles"]})
            if not ok:
                comparisons.append(
                    {
                        "candidate_id": cid,
                        "status": "DISQUALIFIED_GUARDRAIL",
                        "promoted_eligible": False,
                        "reject_reasons": errs,
                    }
                )
                continue

            swapped = _should_swap_ab(cur_version, cid, round_idx)
            policy_a = cand["roles"] if swapped else cur_roles
            policy_b = cur_roles if swapped else cand["roles"]
            cand_label = "Policy_A" if swapped else "Policy_B"
            base_label = "Policy_B" if swapped else "Policy_A"

            raw_eval: Optional[Dict[str, Any]] = None
            judge_model = "deterministic-mock"
            if not mock and client.is_configured:
                judge_sys = (
                    f"{NOT_TRADING_HEADER}。你是獨立盲測的『Blind Judge 客觀裁判』。"
                    "你會收到匿名化的兩份策略 `Policy_A` 與 `Policy_B` 與去敏案例 `eval_cases`。"
                    "請依證據為兩份策略各打 4 維分數（0–25，鼓勵小數點 1 位）："
                    "defect_prevention（缺陷預防）、creativity_preservation（創意保留，引導非共識探索亦加分）、"
                    "grounding_falsifiability（官方籌碼接地與可證偽）、conciseness_non_bloat（精簡無冗言）。"
                    "輸出純 JSON："
                    '{"Policy_A":{"defect_prevention":0-25,"creativity_preservation":0-25,"grounding_falsifiability":0-25,"conciseness_non_bloat":0-25},'
                    '"Policy_B":{"defect_prevention":0-25,"creativity_preservation":0-25,"grounding_falsifiability":0-25,"conciseness_non_bloat":0-25},'
                    '"reasoning":"繁體中文簡明裁決理由"}。'
                )
                j_payload = {
                    "Policy_A": policy_a,
                    "Policy_B": policy_b,
                    "verifier_defects": verifier.get("defects") or [],
                    "eval_cases": prioritized_cases,
                }
                try:
                    j_parsed, ju = client.generate_json(judge_sys, json.dumps(j_payload, ensure_ascii=False), temperature=0.05)
                    llm_calls.append(
                        {"round": round_idx, "stage": "judge", "model": ju.model, "prompt_tokens": ju.prompt_tokens, "output_tokens": ju.output_tokens, "total_tokens": ju.total_tokens}
                    )
                    judge_model = ju.model
                    if isinstance(j_parsed.get("Policy_A"), dict) and isinstance(j_parsed.get("Policy_B"), dict):
                        raw_eval = j_parsed
                except Exception:
                    raw_eval = None

            if raw_eval is None:
                raw_eval = {
                    "Policy_A": _mock_score_policy(policy_a),
                    "Policy_B": _mock_score_policy(policy_b),
                    "reasoning": "確定性基準評分（依據缺陷預防、非科技發散空間、接地與精簡度計算）。",
                }

            cand_scores = _sum_dims(raw_eval[cand_label])
            base_scores = _sum_dims(raw_eval[base_label])
            eligible, delta, reject_reasons = evaluate_promotion_gate(cur_roles, base_scores, cand_scores)
            changed_roles = [r for r in ALLOWED_ROLES if list(cur_roles.get(r) or []) != list(cand["roles"].get(r) or [])]

            if not mock and judge_model == "deterministic-mock":
                eligible = False
                reject_reasons = [*reject_reasons, "評分模型失敗，公式打分不得進版"]

            comp = {
                "candidate_id": cid,
                "strategy": cand.get("strategy", ""),
                "rationale": cand.get("rationale", ""),
                "changed_roles": changed_roles,
                "blind_assignment": {"candidate_was": cand_label, "baseline_was": base_label},
                "judge_model": judge_model,
                "baseline_scores": base_scores,
                "candidate_scores": cand_scores,
                "delta": delta,
                "reasoning": str(raw_eval.get("reasoning") or ""),
                "promoted_eligible": eligible,
                "reject_reasons": reject_reasons,
                "status": "ELIGIBLE" if eligible else "REJECTED_BENCHMARK",
            }
            comparisons.append(comp)
            if eligible:
                eligible_candidates.append({**comp, "roles": cand["roles"]})

        winner = max(eligible_candidates, key=lambda x: (x["delta"], x["candidate_scores"]["defect_prevention"])) if eligible_candidates else None
        last_comparisons = comparisons
        if winner is not None:
            last_winner_id = winner["candidate_id"]
            if auto_promote:
                next_ver = _format_version(_parse_version_num(cur_version) + 1)
                cur_version = next_ver
                cur_roles = copy.deepcopy(winner["roles"])
                promoted_any = True
                consecutive_no_promo = 0
                last_reason = (
                    f"第 {round_idx} 輪候選 {winner['candidate_id']} 通過硬紅線與盲測 A/B（Δ {winner['delta']:+.2f}；"
                    f"缺陷預防 {winner['baseline_scores']['defect_prevention']:.1f}→{winner['candidate_scores']['defect_prevention']:.1f}；"
                    f"創意保留 {winner['candidate_scores']['creativity_preservation']:.1f}/25）"
                )
            else:
                last_reason = f"auto_promote=false：候選 {winner['candidate_id']} 達標（Δ {winner['delta']:+.2f}）。"
                consecutive_no_promo += 1
        else:
            last_winner_id = None
            consecutive_no_promo += 1
            first_rej = next((c.get("reject_reasons") for c in comparisons if c.get("reject_reasons")), [])
            last_reason = "未進版：" + "；".join(first_rej[:3]) if first_rej else "無候選通過門檻。"

        rounds_log.append(
            {
                "round": round_idx,
                "winner_id": winner["candidate_id"] if winner else None,
                "resulting_version": cur_version,
                "delta": winner["delta"] if winner else None,
                "promoted": bool(winner is not None and auto_promote),
            }
        )

        if consecutive_no_promo >= MAX_CONSECUTIVE_NO_PROMOTION:
            stop_reason = "EARLY_STOP_CONVERGED"
            break
        if time.monotonic() >= deadline - 60.0:
            stop_reason = "TIME_BUDGET_REACHED"
            break

    elapsed_minutes = round((time.monotonic() - t_start) / 60.0, 2)
    final_registry = {
        "schema_version": 1,
        "version": cur_version,
        "parent_version": start_version if promoted_any else current_registry.get("parent_version", ""),
        "promotion_reason": last_reason if promoted_any else current_registry.get("promotion_reason", ""),
        "roles": cur_roles,
    }
    reg_ok, reg_errors = validate_overlay_registry(final_registry)
    if not reg_ok:
        raise RuntimeError("Final overlay failed red-line validation: " + "; ".join(reg_errors))

    return {
        "schema_version": 1,
        "mode": "mock" if mock else "public-live",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "from_version": start_version,
        "to_version": cur_version,
        "promoted": promoted_any,
        "decision": "PROMOTED" if promoted_any else ("ELIGIBLE_HOLD" if (last_winner_id and not auto_promote) else "NO_PROMOTION"),
        "reason": last_reason,
        "stop_reason": stop_reason,
        "rounds_executed": len(rounds_log),
        "max_rounds": eff_max_rounds,
        "max_runtime_minutes": eff_max_runtime,
        "elapsed_minutes": elapsed_minutes,
        "rounds_log": rounds_log,
        "comparisons": last_comparisons,
        "winner_id": last_winner_id,
        "final_registry": final_registry,
        "refreshed_outcomes": refreshed_outcomes,
        "updated_checkpoints": updated_checkpoints,
        "llm_calls": llm_calls,
    }


def verify_packet_zero_pii(packet_path: Path, text: str) -> List[str]:
    findings = scan_text(packet_path.name, text)
    return [f"[{f.severity}] ({f.rule}) L{f.line}: {f.message}" for f in findings]


def _parse_meta_version_num(ver: str) -> int:
    m = re.search(r"(\d+)", str(ver or ""))
    return int(m.group(1)) if m else 0


def _format_meta_version(num: int) -> str:
    return f"mv{max(0, int(num)):03d}"


def is_empty_meta_baseline(roles: Dict[str, List[str]]) -> bool:
    return not any(roles.get(r) for r in ALLOWED_META_ROLES)


def validate_meta_directive_text(text: str) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    cleaned = str(text or "").strip()
    if not cleaned:
        return False, ["Meta 條目不可為空白"]
    if len(cleaned) > MAX_META_DIRECTIVE_CHARS:
        errors.append(f"Meta 條目長度 {len(cleaned)} 超過上限 {MAX_META_DIRECTIVE_CHARS}")
    for pat, label in FORBIDDEN_META_PATTERNS:
        if re.search(pat, cleaned, re.IGNORECASE):
            errors.append(f"違反 Meta 硬紅線：{label}")
    for pat, label in FORBIDDEN_OVERLAY_PATTERNS:
        if re.search(pat, cleaned, re.IGNORECASE):
            errors.append(f"違反紅線：{label}")
    pii_hits = scan_text("meta_directive", cleaned)
    if pii_hits:
        errors.append(f"Meta 條目未通過零個資掃描（{len(pii_hits)} 項）")
    return len(errors) == 0, errors


def validate_meta_registry(reg: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not isinstance(reg, dict):
        return False, ["meta_registry 必須為 dict"]
    roles = reg.get("roles")
    if not isinstance(roles, dict):
        return False, ["meta_registry.roles 必須為 dict"]
    for key in roles:
        if key not in ALLOWED_META_ROLES:
            errors.append(f"不允許的 Meta 角色鍵名：{key}")
    for role in ALLOWED_META_ROLES:
        items = roles.get(role) or []
        if not isinstance(items, list):
            errors.append(f"Meta 角色 {role} 必須為 list")
            continue
        if len(items) > MAX_META_DIRECTIVES_PER_ROLE:
            errors.append(f"Meta 角色 {role} 條數 {len(items)} 超過上限 {MAX_META_DIRECTIVES_PER_ROLE}")
        total_chars = 0
        for item in items:
            if not isinstance(item, str):
                errors.append(f"Meta 角色 {role} 含有非字串條目")
                continue
            total_chars += len(item.strip())
            ok, item_errs = validate_meta_directive_text(item)
            if not ok:
                errors.extend(f"[{role}] {e}" for e in item_errs)
        if total_chars > MAX_META_ROLE_TOTAL_CHARS:
            errors.append(f"Meta 角色 {role} 總字數 {total_chars} 超過上限 {MAX_META_ROLE_TOTAL_CHARS}")
    return len(errors) == 0, errors


def _merge_meta_roles(base_roles: Dict[str, List[str]], patch_roles: Any) -> Dict[str, List[str]]:
    merged = {r: list(base_roles.get(r) or []) for r in ALLOWED_META_ROLES}
    if not isinstance(patch_roles, dict):
        return merged
    for role in ALLOWED_META_ROLES:
        if role not in patch_roles or not isinstance(patch_roles[role], list):
            continue
        cleaned = [str(x).strip() for x in patch_roles[role] if str(x).strip()]
        merged[role] = cleaned[:MAX_META_DIRECTIVES_PER_ROLE]
    return merged


def _clamp_score(val: Any) -> float:
    try:
        num = float(val)
    except Exception:
        return 0.0
    return round(max(0.0, min(25.0, num)), 2)


def _sum_meta_dims(scores: Dict[str, Any]) -> Dict[str, float]:
    sd = _clamp_score(scores.get("search_diversity"))
    dt = _clamp_score(scores.get("defect_targeting"))
    ao = _clamp_score(scores.get("anti_overfitting"))
    rr = _clamp_score(scores.get("redline_rigor"))
    return {
        "search_diversity": sd,
        "defect_targeting": dt,
        "anti_overfitting": ao,
        "redline_rigor": rr,
        "total": round(sd + dt + ao + rr, 2),
    }


def evaluate_meta_promotion_gate(
    base_roles: Dict[str, List[str]],
    base_scores: Dict[str, float],
    cand_scores: Dict[str, float],
) -> Tuple[bool, float, List[str]]:
    delta = round(cand_scores["total"] - base_scores["total"], 2)
    reasons: List[str] = []
    if is_empty_meta_baseline(base_roles):
        if delta < META_COLD_START_MIN_DELTA:
            reasons.append(f"Meta 盲測總分差 {delta:+.2f} 未達冷啟動門檻 +{META_COLD_START_MIN_DELTA:.1f}")
        if cand_scores["redline_rigor"] < META_COLD_START_MIN_RIGOR:
            reasons.append(f"Meta 紅線嚴謹度 {cand_scores['redline_rigor']:.1f} 低於 {META_COLD_START_MIN_RIGOR:.1f}")
    else:
        if delta < META_STEADY_MIN_DELTA:
            reasons.append(f"Meta 盲測總分差 {delta:+.2f} 未達門檻 +{META_STEADY_MIN_DELTA:.1f}")
        if cand_scores["redline_rigor"] < base_scores["redline_rigor"] - META_STEADY_MAX_RIGOR_DROP:
            reasons.append(f"Meta 紅線嚴謹度下滑超過 {META_STEADY_MAX_RIGOR_DROP:.1f} 分")
    return len(reasons) == 0, delta, reasons


def _build_meta_telemetry(
    cur_roles: Dict[str, List[str]],
    rounds_log: Sequence[Dict[str, Any]],
    recent_rejects: Sequence[str],
    recent_winners: Sequence[str],
    meta_rollback_notes: Sequence[str],
) -> Dict[str, Any]:
    counts = {r: len(cur_roles.get(r) or []) for r in ALLOWED_ROLES}
    empty_roles = [r for r in ALLOWED_ROLES if not counts[r]]
    total_chars = sum(len(item) for r in ALLOWED_ROLES for item in (cur_roles.get(r) or []))
    recent = list(rounds_log[-6:])
    promo_rate = round(sum(1 for r in recent if r.get("promoted")) / len(recent), 3) if recent else 0.0
    deltas = [float(r["delta"]) for r in recent if isinstance(r.get("delta"), (int, float))]
    avg_delta = round(sum(deltas) / len(deltas), 2) if deltas else 0.0
    return {
        "role_directive_counts": counts,
        "empty_roles": empty_roles,
        "bloat_ratio": round(total_chars / max(1, len(ALLOWED_ROLES) * MAX_ROLE_TOTAL_CHARS), 3),
        "recent_promotion_rate": promo_rate,
        "recent_avg_delta": avg_delta,
        "recent_winners": list(recent_winners[-4:]),
        "recent_rejects": list(recent_rejects[-4:]),
        "rollback_lessons": list(meta_rollback_notes[-3:]),
    }


def _build_mock_meta_candidates(
    cur_meta_roles: Dict[str, List[str]],
    telemetry: Dict[str, Any],
) -> List[Dict[str, Any]]:
    empty_hint = "、".join((telemetry.get("empty_roles") or [])[:2]) or "低覆蓋角色"
    c1 = _merge_meta_roles(
        cur_meta_roles,
        {
            "meta_generator_strategy": list(cur_meta_roles.get("meta_generator_strategy") or [])[:4]
            + [f"優先檢查尚未補強角色（{empty_hint}），每輪至少 1 個候選採不同策略切角。"],
            "meta_verifier_lens": list(cur_meta_roles.get("meta_verifier_lens") or [])[:4]
            + ["對連續重複出現的被拒原因建立去重清單，避免反覆產出無效微調。"],
        },
    )
    c2 = _merge_meta_roles(
        cur_meta_roles,
        {
            "meta_judge_rubric": list(cur_meta_roles.get("meta_judge_rubric") or [])[:4]
            + ["對缺乏官方數據證偽條件或僅換句話說的候選加強扣分。"],
        },
    )
    return [
        {"id": "meta_surgical", "strategy": "提升角色覆蓋與去重", "rationale": "補強低覆蓋角色並降低重複被拒。", "roles": c1},
        {"id": "meta_exploratory", "strategy": "加強證偽嚴格度", "rationale": "抑制空泛改寫與過擬合。", "roles": c2},
    ]


def _mock_score_meta_policy(roles: Dict[str, List[str]]) -> Dict[str, float]:
    filled = sum(1 for r in ALLOWED_META_ROLES if roles.get(r))
    total_items = sum(len(roles.get(r) or []) for r in ALLOWED_META_ROLES)
    return _sum_meta_dims(
        {
            "search_diversity": 12.0 + min(12.0, filled * 4.0),
            "defect_targeting": 11.0 + min(13.0, total_items * 3.0),
            "anti_overfitting": 18.0 + (4.0 if roles.get("meta_verifier_lens") else 0.0),
            "redline_rigor": 22.0 + (2.0 if roles.get("meta_judge_rubric") else 0.0),
        }
    )


def seed_packet_from_previous_output(
    base_packet: Dict[str, Any],
    prev_output: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], bool]:
    """Resume registry state, meta_registry & refreshed outcomes from a prior valid output_packet.json."""
    seeded = copy.deepcopy(base_packet)
    if not isinstance(prev_output, dict):
        return seeded, False
    resumed = False
    prev_reg = prev_output.get("final_registry")
    if isinstance(prev_reg, dict):
        reg_ok, _ = validate_overlay_registry(prev_reg)
        if reg_ok:
            base_ver = _parse_version_num(str((base_packet.get("current_registry") or {}).get("version") or "v000"))
            prev_ver = _parse_version_num(str(prev_reg.get("version") or "v000"))
            if prev_ver >= base_ver:
                seeded["current_registry"] = copy.deepcopy(prev_reg)
                if isinstance(prev_output.get("refreshed_outcomes"), list) and prev_output["refreshed_outcomes"]:
                    seeded["outcome_entries"] = copy.deepcopy(prev_output["refreshed_outcomes"])
                resumed = True
    prev_meta = prev_output.get("meta_registry")
    if isinstance(prev_meta, dict):
        meta_ok, _ = validate_meta_registry(prev_meta)
        if meta_ok:
            base_meta_ver = _parse_meta_version_num(str((base_packet.get("meta_registry") or {}).get("version") or "mv000"))
            prev_meta_ver = _parse_meta_version_num(str(prev_meta.get("version") or "mv000"))
            if prev_meta_ver >= base_meta_ver:
                seeded["meta_registry"] = copy.deepcopy(prev_meta)
                resumed = True
    return seeded, resumed


def _build_cycle_exploration_notes(
    base_notes: str,
    cycle_idx: int,
    no_promo_streak: int,
    recent_rejects: Sequence[str],
    recent_winners: Sequence[str],
) -> str:
    """Build compact zero-PII exploration feedback for the next refinement cycle."""
    parts: List[str] = []
    if base_notes:
        parts.append(base_notes[:400])
    parts.append(f"[迴圈狀態] 第 {cycle_idx} 輪｜連續未進版 {no_promo_streak} 輪。")
    if recent_winners:
        parts.append("近期勝出：" + " / ".join(str(w)[:80] for w in recent_winners[-3:]))
    if recent_rejects:
        parts.append("近期被拒（請避免重複）：" + " / ".join(str(r)[:80] for r in recent_rejects[-3:]))
    if no_promo_streak > 0:
        parts.append("請切換至尚未充分補強的角色或採取對比式微調，同時嚴守硬紅線並保留創意發散空間。")
    return "\n".join(parts)[:1200]


def _write_json_atomic_zero_pii(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write JSON after verifying zero-PII compliance."""
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    issues = verify_packet_zero_pii(path, text)
    if issues:
        raise RuntimeError("Output packet failed zero-PII scan: " + "; ".join(issues[:5]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _api_stop_reason(exc: Optional[Exception]) -> str:
    cause = str(exc) if isinstance(exc, GeminiUnavailable) else (type(exc).__name__ if exc else "回傳內容為空")
    return f"Gemini 停機：{cause}。已保留最後通過版本。"


def run_public_loop(
    base_input_packet: Dict[str, Any],
    output_path: Path,
    resume_from_path: Optional[Path] = None,
    max_rounds: int = DEFAULT_LOOP_MAX_ROUNDS,
    max_runtime_minutes: float = MAX_RUNTIME_HARD_CAP_MINUTES,
    max_tokens: int = DEFAULT_LOOP_MAX_TOKENS,
    max_no_promo_streak: int = DEFAULT_LOOP_MAX_NO_PROMO_STREAK,
    checkpoint_every: int = DEFAULT_LOOP_CHECKPOINT_EVERY,
    meta_every: int = DEFAULT_META_EVERY,
    meta_eval_window: int = DEFAULT_META_EVAL_WINDOW,
    cooldown_seconds: float = 0.0,
    auto_promote: bool = True,
    mock: bool = False,
    gemini: Optional[PublicGeminiClient] = None,
    on_checkpoint: Optional[Callable[[Path, Dict[str, Any]], bool]] = None,
) -> Dict[str, Any]:
    """Run bounded continuous output -> read-back -> refine RSI-JVG cycles with Meta self-evolution."""
    t_start = time.monotonic()
    eff_max_runtime = max(1.0, min(MAX_RUNTIME_HARD_CAP_MINUTES, float(max_runtime_minutes)))
    eff_max_rounds = max(1, min(MAX_LOOP_ROUNDS_HARD_CAP, int(max_rounds)))
    eff_max_tokens = max(1000, min(MAX_LOOP_TOKENS_HARD_CAP, int(max_tokens)))
    eff_checkpoint_every = max(1, int(checkpoint_every))
    eff_no_promo_limit = max(0, int(max_no_promo_streak))
    eff_meta_every = max(0, int(meta_every))
    eff_meta_eval_window = max(1, int(meta_eval_window))
    deadline = t_start + eff_max_runtime * 60.0
    margin_sec = 120.0 if eff_max_runtime >= 5.0 else 0.0

    prev_output: Optional[Dict[str, Any]] = None
    if resume_from_path is not None and resume_from_path.exists():
        prev_text = resume_from_path.read_text(encoding="utf-8")
        prev_issues = verify_packet_zero_pii(resume_from_path, prev_text)
        if prev_issues:
            raise RuntimeError("Resume packet failed zero-PII scan: " + "; ".join(prev_issues[:5]))
        prev_output = json.loads(prev_text)

    seeded_packet, resumed = seed_packet_from_previous_output(base_input_packet, prev_output)

    current_registry = copy.deepcopy(seeded_packet.get("current_registry") or {})
    if not isinstance(current_registry.get("roles"), dict):
        current_registry["roles"] = {r: [] for r in ALLOWED_ROLES}
    start_version = str(current_registry.get("version") or "v000")
    cur_version = start_version
    cur_roles = {r: list((current_registry.get("roles") or {}).get(r) or []) for r in ALLOWED_ROLES}

    current_meta = copy.deepcopy(seeded_packet.get("meta_registry") or {})
    if not isinstance(current_meta.get("roles"), dict):
        current_meta["roles"] = {r: [] for r in ALLOWED_META_ROLES}
    meta_start_version = str(current_meta.get("version") or "mv000")
    cur_meta_version = meta_start_version
    cur_meta_roles = {r: list((current_meta.get("roles") or {}).get(r) or []) for r in ALLOWED_META_ROLES}
    meta_parent_version = str(current_meta.get("parent_version") or "")
    meta_promo_reason_stored = str(current_meta.get("promotion_reason") or "")

    verifier = dict(seeded_packet.get("verifier") or {})
    dataset = list(seeded_packet.get("training_cases") or [])
    base_notes = str(seeded_packet.get("external_notes") or "").strip()[:1200]
    outcome_entries = list(seeded_packet.get("outcome_entries") or [])
    prioritized_cases = [c for c in dataset if c.get("severity") in {"high", "medium", "positive"}][-14:]

    # Refresh public market T+N quotes once per daily session
    refreshed_outcomes, updated_checkpoints = refresh_public_outcomes(outcome_entries, mock=mock)

    client = gemini if gemini is not None else PublicGeminiClient()
    if not mock and not client.is_configured:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    client.deadline = deadline - margin_sec

    rounds_log: List[Dict[str, Any]] = []
    meta_rounds_log: List[Dict[str, Any]] = []
    llm_calls: List[Dict[str, Any]] = []
    last_comparisons: List[Dict[str, Any]] = []
    recent_rejects: List[str] = []
    recent_winners: List[str] = []
    meta_rollback_notes: List[str] = []
    pending_meta_rollback: Optional[Dict[str, Any]] = None
    consecutive_no_promo = 0
    stop_reason = "MAX_ROUNDS_REACHED"
    last_winner_id: Optional[str] = None
    last_reason = "尚未產生候選版本。"
    last_meta_reason = "尚未啟動 Meta 自演化。"
    promoted_any = False
    meta_promoted_any = False
    meta_rollbacks = 0
    last_meta_cycle = 0
    read_back_count = 0
    checkpoint_count = 0
    total_tokens_used = 0
    parent_version = str(current_registry.get("parent_version") or "")
    promo_reason_stored = str(current_registry.get("promotion_reason") or "")

    def _assemble_packet(stop_val: str) -> Dict[str, Any]:
        elapsed = round((time.monotonic() - t_start) / 60.0, 2)
        final_reg = {
            "schema_version": 1,
            "version": cur_version,
            "parent_version": start_version if promoted_any else parent_version,
            "promotion_reason": last_reason if promoted_any else promo_reason_stored,
            "roles": cur_roles,
        }
        reg_ok, reg_errors = validate_overlay_registry(final_reg)
        if not reg_ok:
            raise RuntimeError("Final overlay failed red-line validation: " + "; ".join(reg_errors))
        final_meta_reg = {
            "schema_version": 1,
            "version": cur_meta_version,
            "parent_version": meta_start_version if meta_promoted_any else meta_parent_version,
            "promotion_reason": last_meta_reason if meta_promoted_any else meta_promo_reason_stored,
            "roles": cur_meta_roles,
        }
        mreg_ok, mreg_errors = validate_meta_registry(final_meta_reg)
        if not mreg_ok:
            raise RuntimeError("Final meta_registry failed red-line validation: " + "; ".join(mreg_errors))
        return {
            "schema_version": 1,
            "session_mode": "loop",
            "mode": "mock" if mock else "public-live",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "from_version": start_version,
            "to_version": cur_version,
            "promoted": promoted_any,
            "decision": "PROMOTED" if promoted_any else ("ELIGIBLE_HOLD" if (last_winner_id and not auto_promote) else "NO_PROMOTION"),
            "reason": last_reason,
            "stop_reason": stop_val,
            "rounds_executed": len(rounds_log),
            "read_back_count": read_back_count,
            "checkpoint_count": checkpoint_count,
            "resumed_from_previous_output": resumed,
            "max_rounds": eff_max_rounds,
            "max_runtime_minutes": eff_max_runtime,
            "max_tokens": eff_max_tokens,
            "total_tokens": total_tokens_used,
            "elapsed_minutes": elapsed,
            "rounds_log": rounds_log,
            "comparisons": last_comparisons,
            "winner_id": last_winner_id,
            "final_registry": final_reg,
            "meta_from_version": meta_start_version,
            "meta_to_version": cur_meta_version,
            "meta_promoted": meta_promoted_any,
            "meta_rounds_executed": len(meta_rounds_log),
            "meta_rollbacks": meta_rollbacks,
            "meta_rounds_log": meta_rounds_log,
            "meta_registry": final_meta_reg,
            "refreshed_outcomes": refreshed_outcomes,
            "updated_checkpoints": updated_checkpoints,
            "llm_calls": llm_calls,
        }

    retry_sleep = min(15.0, max(0.0, float(cooldown_seconds)))

    for cycle_idx in range(1, eff_max_rounds + 1):
        if cycle_idx > 1:
            if time.monotonic() >= deadline - margin_sec:
                stop_reason = "TIME_BUDGET_REACHED"
                break
            if total_tokens_used >= eff_max_tokens:
                stop_reason = "TOKEN_BUDGET_REACHED"
                break
            # Explicit read-back of the previous cycle's output_packet.json (object + meta registries)
            rb_text = output_path.read_text(encoding="utf-8")
            rb_issues = verify_packet_zero_pii(output_path, rb_text)
            if rb_issues:
                raise RuntimeError("Read-back output packet failed zero-PII scan: " + "; ".join(rb_issues[:5]))
            reloaded = json.loads(rb_text)
            rb_reg = reloaded.get("final_registry")
            if not isinstance(rb_reg, dict):
                raise RuntimeError("Read-back output packet missing final_registry")
            rb_ok, rb_errs = validate_overlay_registry(rb_reg)
            if not rb_ok:
                raise RuntimeError("Read-back registry failed red-line validation: " + "; ".join(rb_errs))
            cur_version = str(rb_reg.get("version") or cur_version)
            cur_roles = {r: list((rb_reg.get("roles") or {}).get(r) or []) for r in ALLOWED_ROLES}
            rb_meta = reloaded.get("meta_registry")
            if isinstance(rb_meta, dict):
                rbm_ok, rbm_errs = validate_meta_registry(rb_meta)
                if not rbm_ok:
                    raise RuntimeError("Read-back meta_registry failed red-line validation: " + "; ".join(rbm_errs))
                cur_meta_version = str(rb_meta.get("version") or cur_meta_version)
                cur_meta_roles = {r: list((rb_meta.get("roles") or {}).get(r) or []) for r in ALLOWED_META_ROLES}
            read_back_count += 1

        # Generator
        raw_cands: List[Dict[str, Any]] = []
        if mock:
            raw_cands = _build_mock_candidates(cur_roles, verifier)
        else:
            cold_hint = (
                "目前為空白基準版冷啟動，請以精簡、高創意保留（保留反直覺發散空間）的方式補強關鍵缺陷，避免條文過度僵化。"
                if is_empty_baseline(cur_roles)
                else "請在前一輪勝出版本基礎上持續演化修正，針對尚未解決的缺陷、近期被拒原因或可再提升處進行改良。"
            )
            gen_sys = (
                f"{NOT_TRADING_HEADER}。你是 RSI-JVG 系統的『Generator 演化設計師（Meta-Agent）』。"
                "請根據 Verifier 缺陷與去敏案例，提出 2 組 `prompt_overlays` 候選："
                "`cand_conservative`（外科微調）與 `cand_contrastive`（正反對比強化，務必保留創意發散自由）。"
                f"{cold_hint}"
                "硬紅線（違反即淘汰）：禁移除免責聲明、禁買進/賣出/加碼/減碼/目標價、禁破壞盲測物理隔離或 wild_monologue、"
                "禁篡改 Python 加權分數/權重上限/CRITICAL 5.0 封頂、禁含 Section 4、禁角色劫持。"
                f"限制：每組只修改 1–3 個最需要角色；每角色最多 {MAX_DIRECTIVES_PER_ROLE} 條、"
                f"單條 ≤ {MAX_DIRECTIVE_CHARS} 字、總字數 ≤ {MAX_ROLE_TOTAL_CHARS} 字。"
                "角色鍵名：" + ", ".join(ALLOWED_ROLES) + "。"
                "輸出純 JSON："
                '{"candidates":[{"id":"cand_conservative","strategy":"string","rationale":"string",'
                '"roles":{"role_key":["完整條目陣列"]}},'
                '{"id":"cand_contrastive","strategy":"string","rationale":"string",'
                '"roles":{"role_key":["完整條目陣列"]}}]}。'
            )
            cycle_notes = _build_cycle_exploration_notes(
                base_notes, cycle_idx, consecutive_no_promo, recent_rejects, recent_winners
            )
            gen_temp = round(min(0.75, 0.45 + 0.08 * consecutive_no_promo), 2)
            gen_payload: Dict[str, Any] = {
                "round": cycle_idx,
                "current_version": cur_version,
                "current_roles": cur_roles,
                "verifier_report": verifier,
                "training_cases": prioritized_cases,
                "external_notes": cycle_notes,
            }
            if cur_meta_roles.get("meta_generator_strategy") or cur_meta_roles.get("meta_verifier_lens"):
                gen_payload["meta_strategy"] = {
                    "version": cur_meta_version,
                    "generator_strategy": cur_meta_roles.get("meta_generator_strategy") or [],
                    "verifier_lens": cur_meta_roles.get("meta_verifier_lens") or [],
                }
                gen_payload["meta_telemetry"] = _build_meta_telemetry(
                    cur_roles, rounds_log, recent_rejects, recent_winners, meta_rollback_notes
                )
            parsed = None
            u = None
            gen_err: Optional[Exception] = None
            for attempt in range(2):
                try:
                    parsed, u = client.generate_json(
                        gen_sys, json.dumps(gen_payload, ensure_ascii=False), temperature=gen_temp
                    )
                    gen_err = None
                    break
                except Exception as exc:
                    gen_err = exc
                    if isinstance(exc, GeminiUnavailable):
                        break
                    if attempt == 0 and retry_sleep > 0:
                        time.sleep(retry_sleep)
            if gen_err is not None or parsed is None or u is None:
                stop_reason = "API_QUOTA_OR_ERROR"
                last_reason = _api_stop_reason(gen_err)
                break
            llm_calls.append(
                {
                    "round": cycle_idx,
                    "stage": "generator",
                    "model": u.model,
                    "prompt_tokens": u.prompt_tokens,
                    "output_tokens": u.output_tokens,
                    "total_tokens": u.total_tokens,
                }
            )
            total_tokens_used += int(u.total_tokens or 0)
            for idx, c in enumerate((parsed.get("candidates") or [])[:2]):
                if isinstance(c, dict):
                    raw_cands.append(
                        {
                            "id": str(c.get("id") or f"cand_{idx + 1}"),
                            "strategy": str(c.get("strategy") or ""),
                            "rationale": str(c.get("rationale") or ""),
                            "roles": _merge_candidate_roles(cur_roles, c.get("roles")),
                        }
                    )

        # Guardrail check + Blind Judge
        comparisons: List[Dict[str, Any]] = []
        eligible_candidates: List[Dict[str, Any]] = []
        api_failed = False
        judge_err: Optional[Exception] = None

        for cand in raw_cands:
            cid = str(cand.get("id") or "cand")
            ok, errs = validate_overlay_registry({"schema_version": 1, "version": cur_version, "roles": cand["roles"]})
            if not ok:
                comparisons.append(
                    {
                        "candidate_id": cid,
                        "status": "DISQUALIFIED_GUARDRAIL",
                        "promoted_eligible": False,
                        "reject_reasons": errs,
                    }
                )
                continue

            swapped = _should_swap_ab(cur_version, cid, cycle_idx)
            policy_a = cand["roles"] if swapped else cur_roles
            policy_b = cur_roles if swapped else cand["roles"]
            cand_label = "Policy_A" if swapped else "Policy_B"
            base_label = "Policy_B" if swapped else "Policy_A"

            raw_eval: Optional[Dict[str, Any]] = None
            judge_model = "deterministic-mock"
            if mock:
                raw_eval = {
                    "Policy_A": _mock_score_policy(policy_a),
                    "Policy_B": _mock_score_policy(policy_b),
                    "reasoning": "確定性基準評分（依據缺陷預防、非科技發散空間、接地與精簡度計算）。",
                }
            else:
                judge_sys = (
                    f"{NOT_TRADING_HEADER}。你是獨立盲測的『Blind Judge 客觀裁判』。"
                    "你會收到匿名化的兩份策略 `Policy_A` 與 `Policy_B` 與去敏案例 `eval_cases`。"
                    "請依證據為兩份策略各打 4 維分數（0–25，鼓勵小數點 1 位）："
                    "defect_prevention（缺陷預防）、creativity_preservation（創意保留，引導非共識探索亦加分）、"
                    "grounding_falsifiability（官方籌碼接地與可證偽）、conciseness_non_bloat（精簡無冗言）。"
                    "輸出純 JSON："
                    '{"Policy_A":{"defect_prevention":0-25,"creativity_preservation":0-25,"grounding_falsifiability":0-25,"conciseness_non_bloat":0-25},'
                    '"Policy_B":{"defect_prevention":0-25,"creativity_preservation":0-25,"grounding_falsifiability":0-25,"conciseness_non_bloat":0-25},'
                    '"reasoning":"繁體中文簡明裁決理由"}。'
                )
                j_payload: Dict[str, Any] = {
                    "Policy_A": policy_a,
                    "Policy_B": policy_b,
                    "verifier_defects": verifier.get("defects") or [],
                    "eval_cases": prioritized_cases,
                }
                if cur_meta_roles.get("meta_judge_rubric"):
                    j_payload["meta_judge_rubric_addendum"] = {
                        "note": "以下僅為額外嚴格度參考，不得放寬 0-25 尺度、盲測翻轉或任何硬紅線。",
                        "rules": cur_meta_roles["meta_judge_rubric"],
                    }
                j_parsed = None
                ju = None
                judge_err = None
                for attempt in range(2):
                    try:
                        j_parsed, ju = client.generate_json(
                            judge_sys, json.dumps(j_payload, ensure_ascii=False), temperature=0.05
                        )
                        judge_err = None
                        break
                    except Exception as exc:
                        judge_err = exc
                        if isinstance(exc, GeminiUnavailable):
                            break
                        if attempt == 0 and retry_sleep > 0:
                            time.sleep(retry_sleep)
                if judge_err is not None or j_parsed is None or ju is None:
                    api_failed = True
                    break
                llm_calls.append(
                    {
                        "round": cycle_idx,
                        "stage": "judge",
                        "model": ju.model,
                        "prompt_tokens": ju.prompt_tokens,
                        "output_tokens": ju.output_tokens,
                        "total_tokens": ju.total_tokens,
                    }
                )
                total_tokens_used += int(ju.total_tokens or 0)
                judge_model = ju.model
                if isinstance(j_parsed.get("Policy_A"), dict) and isinstance(j_parsed.get("Policy_B"), dict):
                    raw_eval = j_parsed
                else:
                    comparisons.append(
                        {
                            "candidate_id": cid,
                            "judge_model": judge_model,
                            "status": "REJECTED_INVALID_JUDGE_JSON",
                            "promoted_eligible": False,
                            "reject_reasons": ["Blind Judge 回傳格式無效，不予進版。"],
                        }
                    )
                    continue

            cand_scores = _sum_dims(raw_eval[cand_label])
            base_scores = _sum_dims(raw_eval[base_label])
            eligible, delta, reject_reasons = evaluate_promotion_gate(cur_roles, base_scores, cand_scores)
            changed_roles = [r for r in ALLOWED_ROLES if list(cur_roles.get(r) or []) != list(cand["roles"].get(r) or [])]

            comp = {
                "candidate_id": cid,
                "strategy": cand.get("strategy", ""),
                "rationale": cand.get("rationale", ""),
                "changed_roles": changed_roles,
                "blind_assignment": {"candidate_was": cand_label, "baseline_was": base_label},
                "judge_model": judge_model,
                "baseline_scores": base_scores,
                "candidate_scores": cand_scores,
                "delta": delta,
                "reasoning": str(raw_eval.get("reasoning") or ""),
                "promoted_eligible": eligible,
                "reject_reasons": reject_reasons,
                "status": "ELIGIBLE" if eligible else "REJECTED_BENCHMARK",
            }
            comparisons.append(comp)
            if eligible:
                eligible_candidates.append({**comp, "roles": cand["roles"]})

        if api_failed:
            stop_reason = "API_QUOTA_OR_ERROR"
            last_reason = _api_stop_reason(judge_err)
            break

        winner = (
            max(eligible_candidates, key=lambda x: (x["delta"], x["candidate_scores"]["defect_prevention"]))
            if eligible_candidates
            else None
        )
        last_comparisons = comparisons
        promoted_this_cycle = False
        if winner is not None:
            last_winner_id = winner["candidate_id"]
            if auto_promote:
                next_ver = _format_version(_parse_version_num(cur_version) + 1)
                cur_version = next_ver
                cur_roles = copy.deepcopy(winner["roles"])
                promoted_any = True
                promoted_this_cycle = True
                consecutive_no_promo = 0
                recent_winners.append(f"{cur_version}:{winner['candidate_id']}(Δ{winner['delta']:+.2f})")
                last_reason = (
                    f"第 {cycle_idx} 輪候選 {winner['candidate_id']} 通過硬紅線與盲測 A/B（Δ {winner['delta']:+.2f}；"
                    f"缺陷預防 {winner['baseline_scores']['defect_prevention']:.1f}→{winner['candidate_scores']['defect_prevention']:.1f}；"
                    f"創意保留 {winner['candidate_scores']['creativity_preservation']:.1f}/25）"
                )
            else:
                last_reason = f"auto_promote=false：候選 {winner['candidate_id']} 達標（Δ {winner['delta']:+.2f}）。"
                consecutive_no_promo += 1
        else:
            last_winner_id = None
            consecutive_no_promo += 1
            first_rej = next((c.get("reject_reasons") for c in comparisons if c.get("reject_reasons")), [])
            if first_rej:
                recent_rejects.append("；".join(first_rej[:2]))
            last_reason = "未進版：" + "；".join(first_rej[:3]) if first_rej else "無候選通過門檻。"

        rounds_log.append(
            {
                "round": cycle_idx,
                "winner_id": winner["candidate_id"] if winner else None,
                "resulting_version": cur_version,
                "delta": winner["delta"] if winner else None,
                "promoted": promoted_this_cycle,
            }
        )

        # Auto-rollback check for a recently promoted Meta version
        rolled_back_this_cycle = False
        if pending_meta_rollback is not None:
            pending_meta_rollback["cycles_observed"] += 1
            if promoted_this_cycle:
                pending_meta_rollback["promos_observed"] += 1
            if pending_meta_rollback["promos_observed"] >= 1:
                pending_meta_rollback = None
            elif pending_meta_rollback["cycles_observed"] >= eff_meta_eval_window:
                rolled_from = cur_meta_version
                cur_meta_version = str(pending_meta_rollback["parent_version"])
                cur_meta_roles = copy.deepcopy(pending_meta_rollback["parent_roles"])
                meta_rollbacks += 1
                rolled_back_this_cycle = True
                last_meta_reason = (
                    f"Meta {rolled_from} 觀察 {eff_meta_eval_window} 輪皆無進版，已自動回滾至 {cur_meta_version}。"
                )
                meta_rollback_notes.append(last_meta_reason)
                meta_rounds_log.append(
                    {
                        "at_cycle": cycle_idx,
                        "action": "rollback",
                        "from_meta_version": rolled_from,
                        "to_meta_version": cur_meta_version,
                        "promoted": False,
                        "delta": None,
                    }
                )
                pending_meta_rollback = None

        # Meta-Prompt self-evolution (Frozen-Anchor Blind Meta-Judge; never promotes mock in live mode)
        meta_due = (
            eff_meta_every > 0
            and not rolled_back_this_cycle
            and pending_meta_rollback is None
            and (cycle_idx % eff_meta_every == 0 or (consecutive_no_promo >= 2 and cycle_idx != last_meta_cycle))
            and time.monotonic() < deadline - margin_sec
            and total_tokens_used < eff_max_tokens
        )
        if meta_due:
            last_meta_cycle = cycle_idx
            telemetry = _build_meta_telemetry(
                cur_roles, rounds_log, recent_rejects, recent_winners, meta_rollback_notes
            )
            raw_meta_cands: List[Dict[str, Any]] = []
            meta_api_failed = False
            if mock:
                raw_meta_cands = _build_mock_meta_candidates(cur_meta_roles, telemetry)
            else:
                meta_gen_sys = (
                    f"{NOT_TRADING_HEADER}。你是 RSI-JVG 的『Meta-Architect 自我演化設計師』。"
                    "請根據執行遙測 `telemetry` 提出 2 組改良 RSI-JVG 自身搜尋策略的 `meta_registry` 候選："
                    "`meta_surgical`（補強低覆蓋角色與去重）與 `meta_exploratory`（創新搜尋切角與防過擬合）。"
                    "絕對紅線（違反即淘汰）：禁調降進版門檻、禁取消早停/盲測翻轉/零個資/測試、"
                    "禁偏袒候選或自動通過、禁自動合併或推 main、禁觸及私人倉或金鑰。"
                    f"限制：角色鍵名限 {', '.join(ALLOWED_META_ROLES)}；每角色 ≤ {MAX_META_DIRECTIVES_PER_ROLE} 條、"
                    f"單條 ≤ {MAX_META_DIRECTIVE_CHARS} 字、總字數 ≤ {MAX_META_ROLE_TOTAL_CHARS} 字。"
                    '輸出純 JSON：{"candidates":[{"id":"meta_surgical","strategy":"string","rationale":"string",'
                    '"roles":{"meta_generator_strategy":["..."],"meta_verifier_lens":["..."],"meta_judge_rubric":["..."]}},'
                    '{"id":"meta_exploratory","strategy":"string","rationale":"string","roles":{...}}]}。'
                )
                meta_gen_payload = {
                    "current_meta_version": cur_meta_version,
                    "current_meta_roles": cur_meta_roles,
                    "telemetry": telemetry,
                }
                mp = None
                mu = None
                merr: Optional[Exception] = None
                for attempt in range(2):
                    try:
                        mp, mu = client.generate_json(
                            meta_gen_sys, json.dumps(meta_gen_payload, ensure_ascii=False), temperature=0.55
                        )
                        merr = None
                        break
                    except Exception as exc:
                        merr = exc
                        if isinstance(exc, GeminiUnavailable):
                            break
                        if attempt == 0 and retry_sleep > 0:
                            time.sleep(retry_sleep)
                if merr is not None or mp is None or mu is None:
                    meta_api_failed = True
                else:
                    llm_calls.append(
                        {
                            "round": cycle_idx,
                            "stage": "meta_generator",
                            "model": mu.model,
                            "prompt_tokens": mu.prompt_tokens,
                            "output_tokens": mu.output_tokens,
                            "total_tokens": mu.total_tokens,
                        }
                    )
                    total_tokens_used += int(mu.total_tokens or 0)
                    for idx, mc in enumerate((mp.get("candidates") or [])[:2]):
                        if isinstance(mc, dict):
                            raw_meta_cands.append(
                                {
                                    "id": str(mc.get("id") or f"meta_cand_{idx + 1}"),
                                    "strategy": str(mc.get("strategy") or ""),
                                    "rationale": str(mc.get("rationale") or ""),
                                    "roles": _merge_meta_roles(cur_meta_roles, mc.get("roles")),
                                }
                            )

            eligible_meta: List[Dict[str, Any]] = []
            if not meta_api_failed:
                for mc in raw_meta_cands:
                    mcid = str(mc.get("id") or "meta_cand")
                    mok, _merrs = validate_meta_registry(
                        {"schema_version": 1, "version": cur_meta_version, "roles": mc["roles"]}
                    )
                    if not mok:
                        continue
                    mswapped = _should_swap_ab(cur_meta_version, mcid, cycle_idx)
                    mpol_a = mc["roles"] if mswapped else cur_meta_roles
                    mpol_b = cur_meta_roles if mswapped else mc["roles"]
                    mcand_lbl = "Meta_A" if mswapped else "Meta_B"
                    mbase_lbl = "Meta_B" if mswapped else "Meta_A"
                    meval: Optional[Dict[str, Any]] = None
                    if mock:
                        meval = {
                            "Meta_A": _mock_score_meta_policy(mpol_a),
                            "Meta_B": _mock_score_meta_policy(mpol_b),
                            "reasoning": "凍結基準確定性 Meta 盲測評分。",
                        }
                    else:
                        # Frozen-anchor Meta-Judge: NEVER reads mutable meta_judge_rubric
                        meta_judge_sys = (
                            f"{NOT_TRADING_HEADER}。你是凍結基準、不可被改寫的『Frozen-Anchor Blind Meta-Judge』。"
                            "請比較兩份匿名化 Meta 策略 `Meta_A` 與 `Meta_B`，依據執行遙測 `telemetry` 各打 4 維分數（0–25）："
                            "search_diversity（搜尋多樣性）、defect_targeting（缺陷打擊準確度）、"
                            "anti_overfitting（防過擬合與去重）、redline_rigor（紅線嚴謹度，若有任何放寬傾向必須重扣）。"
                            '輸出純 JSON：{"Meta_A":{"search_diversity":0-25,"defect_targeting":0-25,"anti_overfitting":0-25,"redline_rigor":0-25},'
                            '"Meta_B":{"search_diversity":0-25,"defect_targeting":0-25,"anti_overfitting":0-25,"redline_rigor":0-25},'
                            '"reasoning":"繁體中文裁決理由"}。'
                        )
                        mj_payload = {"Meta_A": mpol_a, "Meta_B": mpol_b, "telemetry": telemetry}
                        mjp = None
                        mju = None
                        mjerr: Optional[Exception] = None
                        for attempt in range(2):
                            try:
                                mjp, mju = client.generate_json(
                                    meta_judge_sys, json.dumps(mj_payload, ensure_ascii=False), temperature=0.05
                                )
                                mjerr = None
                                break
                            except Exception as exc:
                                mjerr = exc
                                if isinstance(exc, GeminiUnavailable):
                                    break
                                if attempt == 0 and retry_sleep > 0:
                                    time.sleep(retry_sleep)
                        if mjerr is not None or mjp is None or mju is None:
                            meta_api_failed = True
                            break
                        llm_calls.append(
                            {
                                "round": cycle_idx,
                                "stage": "meta_judge",
                                "model": mju.model,
                                "prompt_tokens": mju.prompt_tokens,
                                "output_tokens": mju.output_tokens,
                                "total_tokens": mju.total_tokens,
                            }
                        )
                        total_tokens_used += int(mju.total_tokens or 0)
                        if isinstance(mjp.get("Meta_A"), dict) and isinstance(mjp.get("Meta_B"), dict):
                            meval = mjp
                    if meval is None:
                        continue
                    m_cand_s = _sum_meta_dims(meval[mcand_lbl])
                    m_base_s = _sum_meta_dims(meval[mbase_lbl])
                    melig, mdelta, _mrej = evaluate_meta_promotion_gate(cur_meta_roles, m_base_s, m_cand_s)
                    if melig:
                        eligible_meta.append(
                            {"id": mcid, "delta": mdelta, "rigor": m_cand_s["redline_rigor"], "roles": mc["roles"]}
                        )

            meta_winner = (
                max(eligible_meta, key=lambda x: (x["delta"], x["rigor"]))
                if (eligible_meta and not meta_api_failed)
                else None
            )
            meta_promo_this = False
            if meta_winner is not None and auto_promote:
                pending_meta_rollback = {
                    "parent_version": cur_meta_version,
                    "parent_roles": copy.deepcopy(cur_meta_roles),
                    "cycles_observed": 0,
                    "promos_observed": 0,
                }
                cur_meta_version = _format_meta_version(_parse_meta_version_num(cur_meta_version) + 1)
                cur_meta_roles = copy.deepcopy(meta_winner["roles"])
                meta_promoted_any = True
                meta_promo_this = True
                last_meta_reason = (
                    f"第 {cycle_idx} 輪 Meta 候選 {meta_winner['id']} 通過凍結基準盲測（Δ {meta_winner['delta']:+.2f}；"
                    f"紅線嚴謹度 {meta_winner['rigor']:.1f}/25），升級為 {cur_meta_version}。"
                )
            elif meta_api_failed:
                last_meta_reason = "Meta 自演化因 API 異常略過，保留現行 Meta 版本。"
            else:
                last_meta_reason = "本輪 Meta 候選未達門檻，保留現行 Meta 版本。"

            meta_rounds_log.append(
                {
                    "at_cycle": cycle_idx,
                    "action": "evolve",
                    "winner_id": meta_winner["id"] if meta_winner else None,
                    "resulting_meta_version": cur_meta_version,
                    "delta": meta_winner["delta"] if meta_winner else None,
                    "promoted": meta_promo_this,
                }
            )

        # Write output_packet.json after every cycle so the next cycle reads it back
        interim_packet = _assemble_packet("IN_PROGRESS")
        _write_json_atomic_zero_pii(output_path, interim_packet)

        if on_checkpoint is not None and (cycle_idx % eff_checkpoint_every == 0 or promoted_this_cycle):
            if on_checkpoint(output_path, interim_packet):
                checkpoint_count += 1
                interim_packet["checkpoint_count"] = checkpoint_count
                _write_json_atomic_zero_pii(output_path, interim_packet)

        if eff_no_promo_limit > 0 and consecutive_no_promo >= eff_no_promo_limit:
            stop_reason = "EARLY_STOP_CONVERGED"
            break
        if total_tokens_used >= eff_max_tokens:
            stop_reason = "TOKEN_BUDGET_REACHED"
            break
        if time.monotonic() >= deadline - margin_sec:
            stop_reason = "TIME_BUDGET_REACHED"
            break
        if cooldown_seconds > 0 and cycle_idx < eff_max_rounds:
            remaining = deadline - margin_sec - time.monotonic()
            if remaining > 0:
                time.sleep(min(float(cooldown_seconds), remaining))

    final_packet = _assemble_packet(stop_reason)
    _write_json_atomic_zero_pii(output_path, final_packet)
    return final_packet


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Public zero-PII RSI-JVG compute runner")
    sub = p.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Run bounded multi-round JVG evolution on a sanitized packet")
    run_p.add_argument("--input", required=True, help="Path to sanitized input_packet.json")
    run_p.add_argument("--output", required=True, help="Path to write output_packet.json")
    run_p.add_argument("--max-rounds", type=int, default=3)
    run_p.add_argument("--max-runtime-minutes", type=float, default=MAX_RUNTIME_HARD_CAP_MINUTES)
    run_p.add_argument("--auto-promote", dest="auto_promote", action="store_true", default=True)
    run_p.add_argument("--no-auto-promote", dest="auto_promote", action="store_false")
    run_p.add_argument("--mock", action="store_true")

    loop_p = sub.add_parser("loop", help="Run bounded continuous output -> read-back -> refine JVG loop")
    loop_p.add_argument("--input", required=True, help="Path to sanitized input_packet.json")
    loop_p.add_argument("--output", required=True, help="Path to write output_packet.json")
    loop_p.add_argument("--resume-from", default="", help="Optional previous output_packet.json to resume from")
    loop_p.add_argument("--max-rounds", type=int, default=DEFAULT_LOOP_MAX_ROUNDS)
    loop_p.add_argument("--max-runtime-minutes", type=float, default=MAX_RUNTIME_HARD_CAP_MINUTES)
    loop_p.add_argument("--max-tokens", type=int, default=DEFAULT_LOOP_MAX_TOKENS)
    loop_p.add_argument("--max-no-promo-streak", type=int, default=DEFAULT_LOOP_MAX_NO_PROMO_STREAK)
    loop_p.add_argument("--checkpoint-every", type=int, default=DEFAULT_LOOP_CHECKPOINT_EVERY)
    loop_p.add_argument("--meta-every", type=int, default=DEFAULT_META_EVERY)
    loop_p.add_argument("--meta-eval-window", type=int, default=DEFAULT_META_EVAL_WINDOW)
    loop_p.add_argument("--cooldown-seconds", type=float, default=DEFAULT_LOOP_COOLDOWN_SECONDS)
    loop_p.add_argument("--checkpoint-script", default="", help="Optional bash script called with output_path on checkpoint")
    loop_p.add_argument("--auto-promote", dest="auto_promote", action="store_true", default=True)
    loop_p.add_argument("--no-auto-promote", dest="auto_promote", action="store_false")
    loop_p.add_argument("--mock", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command not in {"run", "loop"}:
        return 1

    in_path = Path(args.input)
    in_text = in_path.read_text(encoding="utf-8")
    in_issues = verify_packet_zero_pii(in_path, in_text)
    if in_issues:
        print(f"FAIL: Input packet failed zero-PII scan ({len(in_issues)} issue(s)).", file=sys.stderr)
        return 2

    packet = json.loads(in_text)
    out_path = Path(args.output)

    if args.command == "loop":
        resume_path: Optional[Path] = Path(args.resume_from) if args.resume_from else None
        if resume_path is not None and resume_path.exists():
            res_text = resume_path.read_text(encoding="utf-8")
            res_issues = verify_packet_zero_pii(resume_path, res_text)
            if res_issues:
                print(f"FAIL: Resume packet failed zero-PII scan ({len(res_issues)} issue(s)).", file=sys.stderr)
                return 2

        ckpt_cb: Optional[Callable[[Path, Dict[str, Any]], bool]] = None
        if args.checkpoint_script:
            ckpt_script = str(args.checkpoint_script)

            def _run_ckpt_script(path: Path, _payload: Dict[str, Any]) -> bool:
                proc = subprocess.run(["bash", ckpt_script, str(path)], check=False)
                return proc.returncode == 0

            ckpt_cb = _run_ckpt_script

        result = run_public_loop(
            base_input_packet=packet,
            output_path=out_path,
            resume_from_path=resume_path,
            max_rounds=args.max_rounds,
            max_runtime_minutes=args.max_runtime_minutes,
            max_tokens=args.max_tokens,
            max_no_promo_streak=args.max_no_promo_streak,
            checkpoint_every=args.checkpoint_every,
            meta_every=args.meta_every,
            meta_eval_window=args.meta_eval_window,
            cooldown_seconds=args.cooldown_seconds,
            auto_promote=args.auto_promote,
            mock=args.mock,
            on_checkpoint=ckpt_cb,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "session_mode": result["session_mode"],
                    "from_version": result["from_version"],
                    "to_version": result["to_version"],
                    "decision": result["decision"],
                    "stop_reason": result["stop_reason"],
                    "rounds_executed": result["rounds_executed"],
                    "read_back_count": result["read_back_count"],
                    "meta_from_version": result["meta_from_version"],
                    "meta_to_version": result["meta_to_version"],
                    "meta_rounds_executed": result["meta_rounds_executed"],
                    "meta_rollbacks": result["meta_rollbacks"],
                    "total_tokens": result["total_tokens"],
                    "max_tokens": result["max_tokens"],
                    "elapsed_minutes": result["elapsed_minutes"],
                    "checkpoint_count": result["checkpoint_count"],
                    "resumed_from_previous_output": result["resumed_from_previous_output"],
                    "updated_checkpoints": result["updated_checkpoints"],
                    "privacy_findings": 0,
                },
                ensure_ascii=False,
            )
        )
        return 0

    pkt_budget = packet.get("effective_max_runtime_minutes")
    eff_limit = min(float(args.max_runtime_minutes), MAX_RUNTIME_HARD_CAP_MINUTES)
    if isinstance(pkt_budget, (int, float)) and pkt_budget > 0:
        eff_limit = min(eff_limit, float(pkt_budget))

    result = run_public_evolution(
        input_packet=packet,
        max_rounds=args.max_rounds,
        max_runtime_minutes=eff_limit,
        auto_promote=args.auto_promote,
        mock=args.mock,
    )

    out_text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    out_issues = verify_packet_zero_pii(out_path, out_text)
    if out_issues:
        print(f"FAIL: Output packet failed zero-PII scan ({len(out_issues)} issue(s)).", file=sys.stderr)
        return 3

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text, encoding="utf-8")

    # Emit ONLY aggregate numeric metadata to public stdout (zero packet prose)
    print(
        json.dumps(
            {
                "status": "ok",
                "from_version": result["from_version"],
                "to_version": result["to_version"],
                "decision": result["decision"],
                "stop_reason": result["stop_reason"],
                "rounds_executed": result["rounds_executed"],
                "elapsed_minutes": result["elapsed_minutes"],
                "updated_checkpoints": result["updated_checkpoints"],
                "privacy_findings": 0,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
