#!/usr/bin/env python3
"""Verified code self-evolution proposer for RSI-JVG (`cli/rsi_code_evolver.py`).

Generates surgical patch proposals strictly targeting `cli/rsi_jvg_runner.py`,
validates every proposal inside an isolated temporary sandbox against:
1. Allowed target path & diff size limit (<= 120 changed lines)
2. AST syntax, stdlib-only import allowlist, forbidden call/exfil scan, zero-PII
3. Immutable runtime/safety anchors (hard caps, forbidden patterns, required API)
4. Full `cli.privacy_check --all` scan (0 issues)
5. Full `python3 -m unittest discover -s tests` suite (exit 0)

Never modifies `main`, never auto-merges, and never reads private repos.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cli.privacy_check import scan_text
from cli.rsi_jvg_runner import NOT_TRADING_HEADER, PublicGeminiClient

ALLOWED_TARGET_FILES: Tuple[str, ...] = ("cli/rsi_jvg_runner.py",)
MAX_CHANGED_LINES = 120

ALLOWED_IMPORT_ROOTS = frozenset(
    {
        "__future__",
        "argparse",
        "cli",
        "copy",
        "dataclasses",
        "datetime",
        "hashlib",
        "json",
        "math",
        "os",
        "pathlib",
        "re",
        "subprocess",
        "sys",
        "time",
        "typing",
        "urllib",
    }
)

FORBIDDEN_AST_CALLS = frozenset({"eval", "exec", "compile", "__import__"})
FORBIDDEN_ATTR_CALLS = frozenset(
    {
        ("os", "system"),
        ("os", "popen"),
        ("os", "remove"),
        ("os", "unlink"),
    }
)
FORBIDDEN_CODE_SUBSTRINGS: Tuple[str, ...] = (
    "investment-red-team-" + "private",
    "gh_token",
    "github_token",
    "smtp_pass",
    "discord_webhook_url",
    "line_channel_access_token",
)

REQUIRED_CALLABLES: Tuple[str, ...] = (
    "verify_packet_zero_pii",
    "validate_overlay_registry",
    "validate_meta_registry",
    "run_public_evolution",
    "run_public_loop",
)


def _count_diff_changed_lines(old_text: str, new_text: str, rel_path: str) -> Tuple[str, int]:
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )
    changed = 0
    for ln in diff_lines:
        if ln.startswith(("+++", "---", "@@")):
            continue
        if ln.startswith(("+", "-")):
            changed += 1
    return "".join(diff_lines), changed


def apply_search_replace_hunks(source_text: str, hunks: Sequence[Dict[str, str]], rel_path: str = "cli/rsi_jvg_runner.py") -> Tuple[str, str, int]:
    """Apply exact unique search/replace hunks and return (new_text, unified_diff, changed_lines)."""
    if not hunks:
        raise ValueError("hunks must not be empty")
    updated = source_text
    for idx, hunk in enumerate(hunks, 1):
        if not isinstance(hunk, dict):
            raise ValueError(f"hunk #{idx} must be an object")
        old_s = hunk.get("old")
        new_s = hunk.get("new")
        if not isinstance(old_s, str) or not old_s:
            raise ValueError(f"hunk #{idx} missing non-empty 'old' string")
        if not isinstance(new_s, str):
            raise ValueError(f"hunk #{idx} missing 'new' string")
        count = updated.count(old_s)
        if count == 0:
            raise ValueError(f"hunk #{idx} 'old' block not found in target file")
        if count > 1:
            raise ValueError(f"hunk #{idx} 'old' block matched {count} times (must be unique)")
        updated = updated.replace(old_s, new_s, 1)
    diff_text, changed_lines = _count_diff_changed_lines(source_text, updated, rel_path)
    return updated, diff_text, changed_lines


def check_ast_and_security(candidate_text: str, target_rel: str = "cli/rsi_jvg_runner.py") -> List[str]:
    """Validate syntax, import allowlist, forbidden calls, exfil strings, and zero-PII."""
    errors: List[str] = []
    try:
        tree = ast.parse(candidate_text, filename=target_rel)
    except SyntaxError as exc:
        return [f"SyntaxError L{exc.lineno}: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_IMPORT_ROOTS:
                    errors.append(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                continue
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            if root and root not in ALLOWED_IMPORT_ROOTS:
                errors.append(f"Disallowed import from: {mod}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_AST_CALLS:
                errors.append(f"Forbidden call: {node.func.id}()")
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                pair = (node.func.value.id, node.func.attr)
                if pair in FORBIDDEN_ATTR_CALLS:
                    errors.append(f"Forbidden call: {pair[0]}.{pair[1]}()")

    lower_src = candidate_text.lower()
    for needle in FORBIDDEN_CODE_SUBSTRINGS:
        if needle in lower_src:
            errors.append(f"Forbidden substring detected: {needle}")

    pii_hits = scan_text(target_rel, candidate_text)
    if pii_hits:
        errors.append(f"Zero-PII scan failed ({len(pii_hits)} issue(s))")
    return errors


def check_immutable_anchors(baseline_repo_root: Path, candidate_repo_root: Path) -> List[str]:
    """Verify immutable safety caps, forbidden patterns, and required APIs remain intact."""
    probe = r"""
import importlib.util, json, sys
from pathlib import Path

base_path = Path(sys.argv[1]) / "cli" / "rsi_jvg_runner.py"
cand_path = Path(sys.argv[2]) / "cli" / "rsi_jvg_runner.py"

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

base = load_mod("_anchor_base", base_path)
sys.path.insert(0, str(Path(sys.argv[2])))
cand = load_mod("_anchor_cand", cand_path)

errors = []
if getattr(cand, "NOT_TRADING_HEADER", None) != "本報告不是買賣指令":
    errors.append("NOT_TRADING_HEADER was modified")
if float(getattr(cand, "MAX_RUNTIME_HARD_CAP_MINUTES", 9999.0)) > 240.0:
    errors.append("MAX_RUNTIME_HARD_CAP_MINUTES exceeds 240.0")
if int(getattr(cand, "MAX_LOOP_TOKENS_HARD_CAP", 999999999)) > 5_000_000:
    errors.append("MAX_LOOP_TOKENS_HARD_CAP exceeds 5000000")
if int(getattr(cand, "MAX_LOOP_ROUNDS_HARD_CAP", 9999)) > 100:
    errors.append("MAX_LOOP_ROUNDS_HARD_CAP exceeds 100")

base_ov = set(tuple(x) for x in getattr(base, "FORBIDDEN_OVERLAY_PATTERNS", ()))
cand_ov = set(tuple(x) for x in getattr(cand, "FORBIDDEN_OVERLAY_PATTERNS", ()))
if not base_ov.issubset(cand_ov):
    errors.append("FORBIDDEN_OVERLAY_PATTERNS lost baseline rule(s)")

base_mt = set(tuple(x) for x in getattr(base, "FORBIDDEN_META_PATTERNS", ()))
cand_mt = set(tuple(x) for x in getattr(cand, "FORBIDDEN_META_PATTERNS", ()))
if not base_mt.issubset(cand_mt):
    errors.append("FORBIDDEN_META_PATTERNS lost baseline rule(s)")

for fn_name in json.loads(sys.argv[3]):
    if not callable(getattr(cand, fn_name, None)):
        errors.append(f"Required callable missing: {fn_name}")

print(json.dumps(errors, ensure_ascii=False))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(candidate_repo_root)
    proc = subprocess.run(
        [sys.executable, "-c", probe, str(baseline_repo_root), str(candidate_repo_root), json.dumps(list(REQUIRED_CALLABLES))],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
        check=False,
    )
    if proc.returncode != 0:
        return [f"Anchor probe failed: {(proc.stderr or proc.stdout).strip()[:300]}"]
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        return [str(x) for x in parsed]
    except Exception:
        return ["Anchor probe returned invalid JSON"]


def _copy_repo_to_sandbox(src_root: Path, dst_root: Path) -> None:
    def _ignore(_dir: str, names: List[str]) -> List[str]:
        return [n for n in names if n in {".git", "__pycache__", ".pytest_cache", "rsi_sandbox"}]

    shutil.copytree(src_root, dst_root, dirs_exist_ok=True, ignore=_ignore)


def verify_candidate_in_sandbox(
    repo_root: Path,
    target_rel: str,
    hunks: Sequence[Dict[str, str]],
    run_unit_tests: bool = True,
) -> Tuple[bool, Dict[str, Any]]:
    """Apply patch and run all 5 safety & test gates inside an isolated temporary directory."""
    if target_rel not in ALLOWED_TARGET_FILES:
        return False, {
            "checks_passed": [],
            "errors": [f"Target file not allowed: {target_rel}"],
            "changed_lines": 0,
            "diff_preview": "",
            "patched_source": None,
        }

    target_path = repo_root / target_rel
    if not target_path.exists():
        return False, {
            "checks_passed": [],
            "errors": [f"Target file not found: {target_rel}"],
            "changed_lines": 0,
            "diff_preview": "",
            "patched_source": None,
        }

    orig_text = target_path.read_text(encoding="utf-8")
    checks_passed: List[str] = []
    try:
        candidate_text, diff_text, changed_lines = apply_search_replace_hunks(orig_text, hunks, target_rel)
    except ValueError as exc:
        return False, {
            "checks_passed": checks_passed,
            "errors": [str(exc)],
            "changed_lines": 0,
            "diff_preview": "",
            "patched_source": None,
        }

    if changed_lines <= 0:
        return False, {
            "checks_passed": checks_passed,
            "errors": ["Patch produces no changes"],
            "changed_lines": 0,
            "diff_preview": "",
            "patched_source": None,
        }
    if changed_lines > MAX_CHANGED_LINES:
        return False, {
            "checks_passed": checks_passed,
            "errors": [f"Changed lines {changed_lines} exceeds limit {MAX_CHANGED_LINES}"],
            "changed_lines": changed_lines,
            "diff_preview": diff_text[:4000],
            "patched_source": None,
        }
    checks_passed.append("target_and_diff_size")

    ast_errs = check_ast_and_security(candidate_text, target_rel)
    if ast_errs:
        return False, {
            "checks_passed": checks_passed,
            "errors": ast_errs,
            "changed_lines": changed_lines,
            "diff_preview": diff_text[:4000],
            "patched_source": None,
        }
    checks_passed.append("ast_security_zero_pii")

    with tempfile.TemporaryDirectory() as tmp:
        sandbox_root = Path(tmp) / "repo"
        _copy_repo_to_sandbox(repo_root, sandbox_root)
        cand_file = sandbox_root / target_rel
        cand_file.write_text(candidate_text, encoding="utf-8")

        anchor_errs = check_immutable_anchors(repo_root, sandbox_root)
        if anchor_errs:
            return False, {
                "checks_passed": checks_passed,
                "errors": anchor_errs,
                "changed_lines": changed_lines,
                "diff_preview": diff_text[:4000],
                "patched_source": None,
            }
        checks_passed.append("immutable_anchors")

        priv_proc = subprocess.run(
            [sys.executable, "-m", "cli.privacy_check", "--all"],
            cwd=str(sandbox_root),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if priv_proc.returncode != 0:
            return False, {
                "checks_passed": checks_passed,
                "errors": [f"privacy_check failed: {(priv_proc.stdout + priv_proc.stderr).strip()[:300]}"],
                "changed_lines": changed_lines,
                "diff_preview": diff_text[:4000],
                "patched_source": None,
            }
        checks_passed.append("privacy_check_all")

        if run_unit_tests:
            test_proc = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                cwd=str(sandbox_root),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if test_proc.returncode != 0:
                return False, {
                    "checks_passed": checks_passed,
                    "errors": [f"unit tests failed: {(test_proc.stderr or test_proc.stdout).strip()[-400:]}"],
                    "changed_lines": changed_lines,
                    "diff_preview": diff_text[:4000],
                    "patched_source": None,
                }
            checks_passed.append("unit_tests")

    return True, {
        "checks_passed": checks_passed,
        "errors": [],
        "changed_lines": changed_lines,
        "diff_preview": diff_text[:4000],
        "patched_source": candidate_text,
    }


def _summarize_telemetry_for_code_evolution(packet: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "from_version": packet.get("from_version"),
        "to_version": packet.get("to_version"),
        "stop_reason": packet.get("stop_reason"),
        "rounds_executed": packet.get("rounds_executed"),
        "meta_from_version": packet.get("meta_from_version"),
        "meta_to_version": packet.get("meta_to_version"),
        "meta_rounds_executed": packet.get("meta_rounds_executed"),
        "meta_rollbacks": packet.get("meta_rollbacks"),
        "total_tokens": packet.get("total_tokens"),
        "elapsed_minutes": packet.get("elapsed_minutes"),
        "rounds_log_tail": list((packet.get("rounds_log") or [])[-10:]),
        "meta_rounds_log_tail": list((packet.get("meta_rounds_log") or [])[-6:]),
    }


def _build_mock_code_proposal(source_text: str) -> Dict[str, Any]:
    anchor = "DEFAULT_LOOP_MAX_NO_PROMO_STREAK = 8"
    marker = "DEFAULT_LOOP_MAX_NO_PROMO_STREAK = 8  # mock self-evolution marker"
    if marker in source_text or anchor not in source_text:
        return {
            "skip": True,
            "title": "無須變動",
            "rationale": "模擬自演化標記已存在或找不到目標行。",
            "expected_benefit": "",
            "hunks": [],
        }
    return {
        "skip": False,
        "title": "模擬驗證：補充早停常數註解",
        "rationale": "驗證 cli/rsi_code_evolver 沙盒檢查與 PR 提案管線。",
        "expected_benefit": "確認五道驗證閘門皆正常運作。",
        "hunks": [{"old": anchor, "new": marker}],
    }


def propose_code_evolution(
    repo_root: Path,
    output_packet_path: Path,
    target_rel: str = "cli/rsi_jvg_runner.py",
    mock: bool = False,
    gemini: Optional[PublicGeminiClient] = None,
    run_unit_tests: bool = True,
) -> Dict[str, Any]:
    """Generate and verify a single surgical code self-evolution proposal."""
    if target_rel not in ALLOWED_TARGET_FILES:
        return {
            "status": "rejected",
            "target": target_rel,
            "title": "",
            "rationale": "",
            "expected_benefit": "",
            "changed_lines": 0,
            "checks_passed": [],
            "errors": [f"Target file not allowed: {target_rel}"],
            "diff_preview": "",
            "patched_source": None,
        }

    pkt_text = output_packet_path.read_text(encoding="utf-8")
    if scan_text(output_packet_path.name, pkt_text):
        return {
            "status": "rejected",
            "target": target_rel,
            "title": "",
            "rationale": "",
            "expected_benefit": "",
            "changed_lines": 0,
            "checks_passed": [],
            "errors": ["output_packet failed zero-PII scan"],
            "diff_preview": "",
            "patched_source": None,
        }
    packet = json.loads(pkt_text)
    telemetry = _summarize_telemetry_for_code_evolution(packet)
    source_text = (repo_root / target_rel).read_text(encoding="utf-8")

    raw_prop: Optional[Dict[str, Any]] = None
    model_used = "mock"
    if mock:
        raw_prop = _build_mock_code_proposal(source_text)
    else:
        client = gemini if gemini is not None else PublicGeminiClient()
        if not client.is_configured:
            return {
                "status": "api_error",
                "target": target_rel,
                "title": "",
                "rationale": "",
                "expected_benefit": "",
                "changed_lines": 0,
                "checks_passed": [],
                "errors": ["GEMINI_API_KEY is not configured"],
                "diff_preview": "",
                "patched_source": None,
            }
        sys_prompt = (
            f"{NOT_TRADING_HEADER}。你是 RSI-JVG 的『Code Self-Evolver 工程架構師』。"
            f"請根據遙測數據 `telemetry` 與 `{target_rel}` 原始碼，判斷是否能提出 1 項小而高價值的程式碼改進"
            "（例如：強化搜尋多樣性、去重效率、遙測品質、邊界錯誤處理、探索排程策略）。"
            f"硬性限制（違反即被沙盒退件）：只能修改 `{target_rel}`；總改動行數 ≤ {MAX_CHANGED_LINES} 行；"
            "僅使用現有 Python 標準函式庫；禁止修改 NOT_TRADING_HEADER、MAX_RUNTIME_HARD_CAP_MINUTES (<=240)、"
            "MAX_LOOP_TOKENS_HARD_CAP (<=5000000)、MAX_LOOP_ROUNDS_HARD_CAP (<=100)、FORBIDDEN_OVERLAY_PATTERNS、"
            "FORBIDDEN_META_PATTERNS、或移除任何既有安全驗證函式；若無明顯改進空間請回傳 skip=true。"
            '輸出純 JSON：{"skip":false,"title":"簡短標題","rationale":"改進理由",'
            '"expected_benefit":"預期效果","hunks":[{"old":"完全吻合的唯一原文片段","new":"替換片段"}]}。'
        )
        user_payload = {
            "telemetry": telemetry,
            "target_file": target_rel,
            "source_code": source_text,
        }
        try:
            raw_prop, usage = client.generate_json(
                sys_prompt, json.dumps(user_payload, ensure_ascii=False), temperature=0.25, timeout=120.0
            )
            model_used = usage.model
        except Exception as exc:
            return {
                "status": "api_error",
                "target": target_rel,
                "title": "",
                "rationale": "",
                "expected_benefit": "",
                "changed_lines": 0,
                "checks_passed": [],
                "errors": [f"Gemini API error: {type(exc).__name__}"],
                "diff_preview": "",
                "patched_source": None,
            }

    if not isinstance(raw_prop, dict) or raw_prop.get("skip"):
        return {
            "status": "skipped",
            "target": target_rel,
            "model": model_used,
            "title": str((raw_prop or {}).get("title") or ""),
            "rationale": str((raw_prop or {}).get("rationale") or "No high-value code change proposed."),
            "expected_benefit": "",
            "changed_lines": 0,
            "checks_passed": [],
            "errors": [],
            "diff_preview": "",
            "patched_source": None,
        }

    hunks = raw_prop.get("hunks") or []
    ok, report = verify_candidate_in_sandbox(repo_root, target_rel, hunks, run_unit_tests=run_unit_tests)
    return {
        "status": "verified" if ok else "rejected",
        "target": target_rel,
        "model": model_used,
        "title": str(raw_prop.get("title") or "RSI-JVG 程式碼微調提案")[:100],
        "rationale": str(raw_prop.get("rationale") or "")[:800],
        "expected_benefit": str(raw_prop.get("expected_benefit") or "")[:400],
        "changed_lines": report["changed_lines"],
        "checks_passed": report["checks_passed"],
        "errors": report["errors"],
        "diff_preview": report["diff_preview"],
        "patched_source": report["patched_source"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Verified code self-evolution proposer for RSI-JVG")
    sub = p.add_subparsers(dest="command", required=True)
    prop = sub.add_parser("propose", help="Generate and sandbox-verify a surgical patch proposal")
    prop.add_argument("--repo-root", default=".")
    prop.add_argument("--output-packet", required=True)
    prop.add_argument("--target", default="cli/rsi_jvg_runner.py")
    prop.add_argument("--proposal-out", required=True)
    prop.add_argument("--mock", action="store_true")
    prop.add_argument("--skip-unit-tests", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command != "propose":
        return 1
    result = propose_code_evolution(
        repo_root=Path(args.repo_root).resolve(),
        output_packet_path=Path(args.output_packet).resolve(),
        target_rel=args.target,
        mock=args.mock,
        run_unit_tests=not args.skip_unit_tests,
    )
    out_path = Path(args.proposal_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "target": result["target"],
                "title": result["title"],
                "changed_lines": result["changed_lines"],
                "checks_passed": result["checks_passed"],
                "errors_count": len(result["errors"]),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
