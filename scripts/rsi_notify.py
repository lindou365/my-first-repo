"""RSI-JVG 執行結果推播：GitHub Issue 留言（必送）＋ Email／Discord／LINE（有設定 secret 才送）。

GitHub 會把留言寄成 Email；Issue 標題含 [豆花晨報推送]，供收件端的轉發規則辨識。
僅使用標準函式庫；只輸出版本、耗時、模型等彙總，不含個資。
"""
from __future__ import annotations

import json
import os
import smtplib
import subprocess
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

TITLE = "[豆花晨報推送] RSI-JVG 每日結果"
API = "https://api.github.com"


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def build_message(run: dict, packet: dict | None) -> str:
    """run: conclusion / created_at / html_url。packet 為 None 或早於本次執行時不引用。"""
    created = parse_ts(run["created_at"])
    day = created.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    ok = run["conclusion"] == "success"
    lines = []
    fresh = bool(packet) and parse_ts(packet["generated_at_utc"]) >= created
    if not ok:
        lines.append(f"⚠️ {day} RSI-JVG 沒跑成功（{run['conclusion']}）")
    elif not fresh:
        lines.append(f"✅ {day} RSI-JVG 執行成功，但沒有新的結果檔（離線模擬就是這樣）")
    else:
        moved = packet["from_version"] != packet["to_version"]
        change = "升版" if moved else "沒升版"
        lines.append(f"✅ {day} RSI-JVG 完成：{packet['from_version']} → {packet['to_version']}（{change}）")
        lines.append(f"- 耗時 {packet['elapsed_minutes']} 分鐘，跑了 {packet['rounds_executed']} 輪")
        models = sorted({c["model"] for c in packet.get("llm_calls", []) if c.get("model")})
        judges = {c.get("judge_model") for c in packet.get("comparisons", [])}
        lines.append(f"- 模型：{'、'.join(models) or '查不到'}")
        total_tokens = packet.get("total_tokens")
        if total_tokens is None:
            calc_tokens = sum(int(c.get("total_tokens") or 0) for c in packet.get("llm_calls", []))
            total_tokens = calc_tokens if calc_tokens > 0 else None
        if total_tokens:
            token_line = f"- Token 合計：{int(total_tokens):,}"
            if packet.get("max_tokens"):
                token_line += f"（上限 {int(packet['max_tokens']):,}）"
            if packet.get("stop_reason"):
                token_line += f"｜停止原因：{packet['stop_reason']}"
            lines.append(token_line)
        if packet.get("meta_from_version") and packet.get("meta_to_version"):
            lines.append(
                f"- Meta 自演化：{packet['meta_from_version']} → {packet['meta_to_version']}"
                f"（{packet.get('meta_rounds_executed', 0)} 輪，回滾 {packet.get('meta_rollbacks', 0)} 次）"
            )
        if "deterministic-mock" in judges:
            lines.append("- 🔴 有評分失敗、改用公式打分，這次的升版不可信")
        if len(models) > 1:
            lines.append("- 🔴 同一次執行中途換了模型，分數不能直接比")
        reason = str(packet.get("reason", ""))[:200].replace("@", "＠")
        if reason:
            lines.append(f"- 原因：{reason}")
    lines.append(f"- 執行紀錄：{run['html_url']}")
    lines.append("- 這不是買賣指令")
    return "\n".join(lines)


def post(url: str, body: dict | None, headers: dict, method: str | None = None):
    data = None if body is None else json.dumps(body).encode()
    base = {"Content-Type": "application/json", "User-Agent": "rsi-notify"}
    req = urllib.request.Request(url, data=data, headers={**base, **headers}, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
    return json.loads(raw) if raw else None


def send_email(user: str, password: str, to: str, text: str) -> None:
    """直接寄信（Gmail SMTP）。to 可用逗號分隔多個地址；密碼可含空格。"""
    msg = EmailMessage()
    msg["Subject"] = f"{TITLE} {datetime.now(timezone(timedelta(hours=8))):%Y-%m-%d %H:%M}"
    msg["From"] = user
    msg["To"] = ", ".join(a.strip() for a in to.split(",") if a.strip())
    msg.set_content(text)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as smtp:
        smtp.login(user, "".join(password.split()))
        smtp.send_message(msg)


def load_packet() -> dict | None:
    branch = "origin/rsi-sandbox/session:rsi_sandbox/output_packet.json"
    out = subprocess.run(["git", "show", branch], capture_output=True, text=True)
    return json.loads(out.stdout) if out.returncode == 0 else None


def main() -> int:
    repo, owner = os.environ["REPO"], os.environ["OWNER"]
    gh = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"}
    run = {"conclusion": os.environ["RUN_CONCLUSION"], "created_at": os.environ["RUN_CREATED_AT"],
           "html_url": os.environ["RUN_URL"]}
    text = build_message(run, load_packet())
    if os.environ.get("IS_TEST") == "true":
        text = "【推播測試，不是新的執行】\n" + text

    issues = post(f"{API}/repos/{repo}/issues?state=open&creator=github-actions%5Bbot%5D&per_page=100", None, gh)
    number = next((i["number"] for i in issues if i["title"] == TITLE), None)
    if number is None:
        intro = f"@{owner} 每次 RSI-JVG 跑完，結果會留言在這裡，GitHub 會寄信通知。不要關閉這個 Issue。"
        number = post(f"{API}/repos/{repo}/issues", {"title": TITLE, "body": intro}, gh)["number"]
    made = post(f"{API}/repos/{repo}/issues/{number}/comments", {"body": f"{text}\n\n@{owner}"}, gh)
    print("GitHub Issue：已送出", made["html_url"])

    failed = False
    mail = [os.environ.get(k, "").strip() for k in ("SMTP_USER", "SMTP_PASS", "NOTIFY_EMAIL_TO")]
    if all(mail):
        try:
            send_email(*mail, text)
            print("Email：已送出")
        except Exception as exc:  # 不印地址與伺服器回應
            failed = True
            print(f"Email：失敗 {type(exc).__name__} {getattr(exc, 'smtp_code', '')}")
    else:
        print("Email：未設定 secret，略過")
    hook = os.environ.get("DISCORD_WEBHOOK_URL")
    line_token, line_to = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN"), os.environ.get("LINE_USER_ID")
    targets = {
        "Discord": (hook, {"content": text[:1900]}, {}) if hook else None,
        "LINE": ("https://api.line.me/v2/bot/message/push",
                 {"to": line_to, "messages": [{"type": "text", "text": text[:4900]}]},
                 {"Authorization": f"Bearer {line_token}"}) if line_token and line_to else None,
    }
    for name, target in targets.items():
        if target is None:
            print(f"{name}：未設定 secret，略過")
            continue
        try:
            post(*target)
            print(f"{name}：已送出")
        except Exception as exc:  # 不印網址，避免洩漏 webhook
            failed = True
            print(f"{name}：失敗 {type(exc).__name__} {getattr(exc, 'code', '')}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
