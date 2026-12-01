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
from services.email_layout import render_email, paragraph, button_row, link_fallback, signature

# event -> (subject, headline, body paragraph, eyebrow label)
_EVENTS = {
    "application_received": (
        "We received your application for {role} at {company}",
        "Application received",
        "Thank you for applying for the <b>{role}</b> role at {company}. "
        "Our team will review your profile and you will get every update by email. "
        "You can check your application status any time using the button below.",
        "Application update",
    ),
    "shortlisted": (
        "You're shortlisted for {role} at {company}",
        "You've been shortlisted",
        "Good news! After reviewing your application for <b>{role}</b>, the hiring team at {company} has shortlisted you for the interview process. "
        "You will receive a separate email with the interview details soon.",
        "Application update",
    ),
    "round_cleared": (
        "You cleared the {round} for {role} at {company}",
        "You cleared the {round}",
        "Congratulations! You have successfully cleared the <b>{round}</b> for the <b>{role}</b> role. "
        "The hiring team will contact you about the next step soon.",
        "Interview update",
    ),
    "round_rescheduled": (
        "Your {round} for {role} will be rescheduled",
        "Your interview will be rescheduled",
        "Your <b>{round}</b> for the <b>{role}</b> role needs to be rescheduled. "
        "You will receive a new invitation with a new time shortly. No action is needed from you right now.",
        "Interview update",
    ),
    "ai_interview_received": (
        "We received your AI interview for {role} at {company}",
        "Thank you for completing your interview",
        "We have received your <b>{round}</b> (AI interview) for the <b>{role}</b> role. "
        "The hiring team will review it and get back to you with the next steps.",
        "Interview update",
    ),
    "on_hold": (
        "Update on your application for {role} at {company}",
        "Your application is on hold",
        "The final round for the <b>{role}</b> role at {company} is complete, and the hiring team has put your application "
        "<b>on hold</b> for now. They will share an update with you soon. No action is needed from you right now.",
        "Application update",
    ),
    "selected": (
        "Congratulations! You're selected for {role} at {company}",
        "You've been selected",
        "Congratulations! You have been selected for the <b>{role}</b> role at {company}. "
        "The hiring team will share the offer details with you shortly.",
        "Application update",
    ),
    "rejected": (
        "Update on your application for {role} at {company}",
        "Update on your application",
        "Thank you for your interest in the <b>{role}</b> role at {company} and for the time you invested{round_part}. "
        "After careful consideration, the team has decided not to move forward with your application at this time. "
        "We encourage you to apply for future openings that match your profile.",
        "Application update",
    ),
    "no_show": (
        "Update on your application for {role} at {company}",
        "Update on your application",
        "We noticed you were unable to attend the <b>{round}</b> for the <b>{role}</b> role, so the team is unable to move forward with your application at this time. "
        "If this was due to an emergency, please reply to this email.",
        "Interview update",
    ),
}


def _render(event: str, name: str, role: str, company: str, round_name: str, track_url: str = "") -> Optional[tuple]:
    if event not in _EVENTS:
        return None
    subj_t, head_t, body_t, eyebrow = _EVENTS[event]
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
    body_html = (
        paragraph(f"Hi {html.escape(name or 'there')},")
        + paragraph(body)
        + (button_row([(link_label, link, "primary")]) + link_fallback(link) if link else "")
        + signature(f"{safe['company']} Hiring Team")
    )
    html_body = render_email(
        title=html.unescape(headline),
        eyebrow=eyebrow,
        body_html=body_html,
        preheader=subject,
        footer_note=f"You received this because you applied for {role or 'a role'} at {company or 'this company'} through PRISM.",
    )
    text = (
        f"Hi {name or 'there'},\n\n"
        + html.unescape(body.replace("<b>", "").replace("</b>", ""))
        + (f"\n\n{link_label}: {link}" if link else "")
        + f"\n\nBest regards,\n{company or 'The'} Hiring Team"
        + "\n\n--\nSent by PRISM - ApexNeural"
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
