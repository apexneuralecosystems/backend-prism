"""
AI availability: detect "AI is down" errors (no credits, bad/missing key, rate limit, outage)
and alert the PRISM admin by email - at most once per hour.

Admin address: AI_ALERT_EMAIL (default akshaay.kg@apexneural.com).
"""
import os
import threading
import time

_ALERT_EVERY_SECONDS = int(os.getenv("AI_ALERT_INTERVAL_SECONDS", "3600"))
_last_alert = 0.0
_lock = threading.Lock()

# Text fragments that mean the AI service itself is unavailable (not a problem with the candidate's data)
_UNAVAILABLE_MARKERS = (
    "insufficient_quota", "credit_balance_exhausted", "no credits remaining", "exceeded your current quota",
    "billing", "openai_api_key is not set", "invalid_api_key", "incorrect api key", "error code: 401",
    "error code: 429", "error code: 500", "error code: 502", "error code: 503", "rate limit",
    "connection error", "timed out", "timeout", "call limit reached", "openai request failed",
)
_CREDIT_MARKERS = ("insufficient_quota", "credit_balance_exhausted", "no credits remaining",
                   "exceeded your current quota", "billing")


def is_ai_unavailable(err) -> bool:
    t = str(err or "").lower()
    return any(m in t for m in _UNAVAILABLE_MARKERS)


def _reason(err) -> str:
    t = str(err or "").lower()
    if any(m in t for m in _CREDIT_MARKERS):
        return "OpenAI credits are finished (no balance left on the account)."
    if "api_key is not set" in t or "invalid_api_key" in t or "incorrect api key" in t or "error code: 401" in t:
        return "The OpenAI API key is missing or invalid."
    if "429" in t or "rate limit" in t:
        return "OpenAI is rate-limiting PRISM (too many requests)."
    return "The OpenAI service is not responding."


def report_ai_failure(err, where: str = "") -> None:
    """Call whenever an AI call fails. Sends the admin alert if this is an 'AI is down' error."""
    global _last_alert
    if not is_ai_unavailable(err):
        return
    with _lock:
        now = time.time()
        if now - _last_alert < _ALERT_EVERY_SECONDS:
            return
        _last_alert = now
    threading.Thread(target=_send_alert, args=(str(err), where), daemon=True).start()


def _send_alert(err: str, where: str) -> None:
    # One or more addresses, separated by commas (e.g. "a@x.com,hr@x.com").
    to = [e.strip() for e in os.getenv("AI_ALERT_EMAIL", "akshaay.kg@apexneural.com").split(",") if e.strip()]
    from_email = os.getenv("FROM_EMAIL")
    password = os.getenv("EMAIL_PASSWORD")
    if not to or not from_email or not password:
        print("[ai-alert] cannot send alert: email settings missing")
        return
    reason = _reason(err)
    subject = "PRISM alert: AI is not working - please add OpenAI credits" if "credits" in reason else "PRISM alert: AI is not working"
    text = (
        "Hello,\n\n"
        f"PRISM could not use its AI just now.\n\nReason: {reason}\n"
        f"Where: {where or 'AI agent'}\n"
        f"Time (UTC): {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}\n\n"
        "While this lasts, candidates are asked to try again later and resumes are not scored.\n"
        "Please add credits / fix the key at https://platform.openai.com/settings/organization/billing\n\n"
        f"Technical detail: {err[:300]}\n\n"
        "You will get at most one such alert per hour.\n- PRISM"
    )
    html_body = None
    try:
        from services.email_layout import render_email, paragraph, info_table, callout, esc
        when = time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())
        billing = "https://platform.openai.com/settings/organization/billing"
        body = (
            paragraph("Hello,")
            + paragraph("PRISM could not use its AI just now.")
            + info_table([
                ("Reason", esc(reason)),
                ("Where", esc(where or "AI agent")),
                ("Time (UTC)", esc(when)),
            ])
            + paragraph("While this lasts, candidates are asked to try again later and resumes are not scored.")
            + callout(
                f'<span style="font-family:Consolas,Menlo,monospace;font-size:12px;word-break:break-all;">{esc(err[:300])}</span>',
                tone="neutral", title="Technical detail",
            )
            + paragraph("You will get at most one such alert per hour.", muted=True, size=13)
        )
        html_body = render_email(
            title="AI is not working",
            eyebrow="PRISM alert",
            body_html=body,
            button_text="Add credits / fix the key",
            button_url=billing,
            preheader=reason,
            footer_note="You received this because you are the PRISM admin contact (AI_ALERT_EMAIL).",
        )
    except Exception as e:
        print(f"[ai-alert] html render failed, sending plain text only: {e}")
    try:
        from services.email_service import send_mail
        send_mail(to_emails=to, subject=subject, message=text, password=password, from_email=from_email,
                  html_content=html_body)
        print(f"[ai-alert] sent to {to}: {reason}")
    except Exception as e:
        print(f"[ai-alert] failed to send: {e}")
