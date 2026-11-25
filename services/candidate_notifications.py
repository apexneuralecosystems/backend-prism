"""
Candidate status emails: after every round / decision the candidate gets a short, clear update.
Emails are sent in a worker thread so they never slow down the API response.
(With EMAIL_DRY_RUN=1 they are written to ./outbox instead of being sent.)
"""
import asyncio
import html
import os
from typing import Optional

from services.email_service import send_mail

# event -> (subject, headline, body paragraph, accent colour)
_EVENTS = {
    "application_received": (
        "We received your application for {role} at {company}",
        "Application received",
        "Thank you for applying for the <b>{role}</b> role at {company}. "
        "Our team will review your profile and you will get every update by email. "
        "You can check your application status any time using the button below.",
        "#2563eb",
    ),
    "shortlisted": (
        "You're shortlisted for {role} at {company}",
        "You've been shortlisted",
        "Good news! After reviewing your application for <b>{role}</b>, the hiring team at {company} has shortlisted you for the interview process. "
        "You will receive a separate email with the interview details soon.",
        "#2563eb",
    ),
    "round_cleared": (
        "You cleared the {round} for {role} at {company}",
        "You cleared the {round}",
        "Congratulations! You have successfully cleared the <b>{round}</b> for the <b>{role}</b> role. "
        "The hiring team will contact you about the next step soon.",
        "#059669",
    ),
    "round_rescheduled": (
        "Your {round} for {role} will be rescheduled",
        "Your interview will be rescheduled",
        "Your <b>{round}</b> for the <b>{role}</b> role needs to be rescheduled. "
        "You will receive a new invitation with a new time shortly. No action is needed from you right now.",
        "#d97706",
    ),
    "ai_interview_received": (
        "We received your AI interview for {role} at {company}",
        "Thank you for completing your interview",
        "We have received your <b>{round}</b> (AI interview) for the <b>{role}</b> role. "
        "The hiring team will review it and get back to you with the next steps.",
        "#7c3aed",
    ),
    "selected": (
        "Congratulations! You're selected for {role} at {company}",
        "You've been selected",
        "Congratulations! You have been selected for the <b>{role}</b> role at {company}. "
        "The hiring team will share the offer details with you shortly.",
        "#059669",
    ),
    "rejected": (
        "Update on your application for {role} at {company}",
        "Update on your application",
        "Thank you for your interest in the <b>{role}</b> role at {company} and for the time you invested{round_part}. "
        "After careful consideration, the team has decided not to move forward with your application at this time. "
        "We encourage you to apply for future openings that match your profile.",
        "#475569",
    ),
    "no_show": (
        "Update on your application for {role} at {company}",
        "Update on your application",
        "We noticed you were unable to attend the <b>{round}</b> for the <b>{role}</b> role, so the team is unable to move forward with your application at this time. "
        "If this was due to an emergency, please reply to this email.",
        "#475569",
    ),
}


def _render(event: str, name: str, role: str, company: str, round_name: str, track_url: str = "") -> Optional[tuple]:
    if event not in _EVENTS:
        return None
    subj_t, head_t, body_t, color = _EVENTS[event]
    safe = {
        "role": html.escape(role or "the position"),
        "company": html.escape(company or "the company"),
        "round": html.escape(round_name or "interview round"),
        "round_part": f" in the <b>{html.escape(round_name)}</b>" if round_name else "",
    }
    subject = subj_t.format(
        role=role or "the position", company=company or "the company", round=round_name or "interview round"
    )
    headline = head_t.format(**safe)
    body = body_t.format(**safe)
    frontend = (os.getenv("FRONTEND_PUBLIC_URL") or os.getenv("FRONTEND_URL") or "").rstrip("/")
    link = track_url or (f"{frontend}/jobs" if frontend else "")
    link_label = "Track your application" if track_url else "View your applications"
    link_html = (
        f'<p style="margin:24px 0 0"><a href="{html.escape(link)}" '
        f'style="background:{color};color:#fff;text-decoration:none;padding:10px 18px;border-radius:8px;font-weight:600;display:inline-block">'
        f"{link_label}</a></p>"
        if link else ""
    )
    html_body = f"""<!DOCTYPE html><html><body style="margin:0;background:#f1f5f9;font-family:Arial,Helvetica,sans-serif;color:#1e293b">
<table width="100%" cellpadding="0" cellspacing="0" style="padding:24px 12px"><tr><td align="center">
<table width="100%" cellpadding="0" cellspacing="0" style="max-width:560px;background:#ffffff;border-radius:12px;overflow:hidden">
<tr><td style="background:{color};padding:20px 24px;color:#ffffff;font-size:20px;font-weight:700">{headline}</td></tr>
<tr><td style="padding:24px;font-size:15px;line-height:1.6">
<p style="margin:0 0 12px">Hi {html.escape(name or 'there')},</p>
<p style="margin:0">{body}</p>
{link_html}
<p style="margin:24px 0 0;color:#64748b;font-size:13px">Best regards,<br>{safe['company']} Hiring Team</p>
</td></tr></table>
<p style="color:#94a3b8;font-size:12px;margin:12px 0 0">Sent via PRISM</p>
</td></tr></table></body></html>"""
    text = (
        f"Hi {name or 'there'},\n\n"
        + html.unescape(body.replace("<b>", "").replace("</b>", ""))
        + (f"\n\n{link_label}: {link}" if link else "")
        + f"\n\nBest regards,\n{company or 'The'} Hiring Team"
    )
    return subject, text, html_body


def _send_sync(to_email: str, subject: str, text: str, html_body: str) -> bool:
    from_email = os.getenv("FROM_EMAIL")
    password = os.getenv("EMAIL_PASSWORD")
    if not from_email or not password:
        print("candidate email skipped: FROM_EMAIL/EMAIL_PASSWORD not set")
        return False
    try:
        return bool(send_mail(
            to_emails=to_email, subject=subject, message=text, password=password,
            from_email=from_email, html_content=html_body,
        ))
    except Exception as e:
        print(f"candidate email failed for {to_email}: {e}")
        return False


async def notify_candidate(
    to_email: str,
    event: str,
    name: str = "",
    role: str = "",
    company: str = "",
    round_name: str = "",
    track_url: str = "",
) -> bool:
    """Send a status update email to the candidate. Never raises."""
    try:
        rendered = _render(event, name, role, company, round_name, track_url)
        if not rendered or not to_email:
            return False
        subject, text, html_body = rendered
        return await asyncio.to_thread(_send_sync, to_email, subject, text, html_body)
    except Exception as e:
        print(f"notify_candidate error ({event}, {to_email}): {e}")
        return False


def notify_candidate_background(*args, **kwargs) -> None:
    """Fire-and-forget version (does not delay the API response)."""
    try:
        asyncio.get_running_loop().create_task(notify_candidate(*args, **kwargs))
    except RuntimeError:
        pass
