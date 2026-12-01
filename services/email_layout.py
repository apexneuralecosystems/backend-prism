"""
Shared, table-based email layout for every email PRISM sends.

All styles are inline (Gmail / Outlook safe), no external CSS, no JS.
One small <style> block only adds mobile padding tweaks (ignored where unsupported).

Usage:
    from services.email_layout import render_email, info_table, callout, esc
    html = render_email(
        title="Interview scheduled",
        body_html=paragraph("Hi Jane,") + info_table([("Date", esc(date))]),
        button_text="Join meeting", button_url=link,
        preheader="Your interview is confirmed", footer_note="You received this because ...",
    )
"""
import html as _html
import os
import re
from typing import Iterable, Optional, Sequence, Tuple

# ---- Brand tokens ---------------------------------------------------------
FONT = ("-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif")
MONO = "'SFMono-Regular',Menlo,Consolas,'Liberation Mono','Courier New',monospace"
BG = "#f4f5f7"
CARD = "#ffffff"
HEADER_BG = "#282828"  # exact background colour of apexneural-logo.jpg, so the logo blends in
TEXT = "#111827"
BODY = "#374151"
MUTED = "#6b7280"
BORDER = "#e5e7eb"
PRIMARY = "#2563eb"
PRIMARY_TEXT = "#ffffff"

_TONES = {
    # tone: (background, left border, text colour)
    "info": ("#eff6ff", "#2563eb", "#1e3a8a"),
    "success": ("#ecfdf5", "#059669", "#065f46"),
    "warning": ("#fffbeb", "#d97706", "#78350f"),
    "danger": ("#fef2f2", "#dc2626", "#7f1d1d"),
    "neutral": ("#f9fafb", "#d1d5db", "#374151"),
}


def esc(value) -> str:
    """HTML-escape any user supplied value (None -> '')."""
    return _html.escape("" if value is None else str(value), quote=True)


def frontend_base_url() -> str:
    return (os.getenv("FRONTEND_PUBLIC_URL") or os.getenv("FRONTEND_URL") or "").strip().rstrip("/")


def logo_url() -> str:
    # A public address email clients can always load (e.g. the logo in S3). Falls back to the website.
    explicit = (os.getenv("EMAIL_LOGO_URL") or "").strip()
    if explicit:
        return explicit
    base = frontend_base_url()
    return f"{base}/brand/apexneural-logo.jpg" if base else ""


def support_email() -> str:
    return (os.getenv("SUPPORT_EMAIL") or "hr@apexneural.com").strip()


# ---- Building blocks ------------------------------------------------------
def paragraph(inner_html: str, muted: bool = False, size: int = 15, margin: str = "0 0 16px") -> str:
    color = MUTED if muted else BODY
    return (f'<p style="margin:{margin};font-family:{FONT};font-size:{size}px;'
            f'line-height:1.6;color:{color};">{inner_html}</p>\n')


def section_heading(text_html: str) -> str:
    return (f'<p style="margin:24px 0 8px;font-family:{FONT};font-size:13px;font-weight:600;'
            f'letter-spacing:0.04em;text-transform:uppercase;color:{MUTED};">{text_html}</p>\n')


def button(text: str, url: str, variant: str = "primary") -> str:
    """Bulletproof button. variant: primary (filled) or secondary (outlined)."""
    if variant == "secondary":
        bg, fg, border = CARD, TEXT, "#d1d5db"
    else:
        bg, fg, border = PRIMARY, PRIMARY_TEXT, PRIMARY
    return (
        f'<table role="presentation" cellpadding="0" cellspacing="0" border="0" '
        f'style="border-collapse:separate;display:inline-table;vertical-align:top;margin:0 8px 8px 0;">\n'
        f'<tr><td align="center" bgcolor="{bg}" style="border-radius:8px;background:{bg};'
        f'border:1px solid {border};">\n'
        f'<a href="{esc(url)}" target="_blank" style="display:inline-block;padding:12px 22px;'
        f'font-family:{FONT};font-size:15px;font-weight:600;line-height:20px;color:{fg};'
        f'text-decoration:none;border-radius:8px;">{esc(text)}</a>\n'
        f'</td></tr></table>\n'
    )


def button_row(buttons: Sequence[Tuple[str, str, str]]) -> str:
    """Several buttons side by side (they wrap on small screens). Items: (text, url, variant)."""
    inner = "".join(button(t, u, v) for t, u, v in buttons)
    return f'<div style="margin:8px 0 16px;">\n{inner}</div>\n'


def link_fallback(url: str, label: str = "If the button doesn't work, copy and paste this link into your browser:") -> str:
    return (
        f'<p style="margin:16px 0 0;font-family:{FONT};font-size:13px;line-height:1.5;color:{MUTED};">'
        f'{esc(label)}<br>\n'
        f'<a href="{esc(url)}" target="_blank" style="color:{PRIMARY};text-decoration:underline;'
        f'word-break:break-all;">{esc(url)}</a></p>\n'
    )


def info_table(rows: Iterable[Tuple[str, str]]) -> str:
    """Two-column key/value table. Labels are escaped; values are trusted HTML (escape them first)."""
    out = []
    rows = [r for r in rows if r is not None]
    for i, (label, value_html) in enumerate(rows):
        top = "" if i == 0 else f"border-top:1px solid {BORDER};"
        out.append(
            f'<tr>\n<td valign="top" style="{top}padding:10px 12px 10px 16px;width:34%;font-family:{FONT};'
            f'font-size:13px;line-height:1.5;color:{MUTED};">{esc(label)}</td>\n'
            f'<td valign="top" style="{top}padding:10px 16px 10px 0;font-family:{FONT};font-size:14px;'
            f'line-height:1.5;color:{TEXT};font-weight:500;word-break:break-word;">{value_html}</td>\n</tr>\n'
        )
    return (
        f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" '
        f'style="border-collapse:separate;margin:8px 0 20px;border:1px solid {BORDER};border-radius:8px;'
        f'background:#fafafa;">\n{"".join(out)}</table>\n'
    )


def link(url: str, text: Optional[str] = None) -> str:
    return (f'<a href="{esc(url)}" target="_blank" style="color:{PRIMARY};text-decoration:underline;'
            f'word-break:break-all;">{esc(text if text is not None else url)}</a>')


def callout(inner_html: str, tone: str = "info", title: str = "") -> str:
    bg, bar, fg = _TONES.get(tone, _TONES["info"])
    head = (f'<p style="margin:0 0 4px;font-family:{FONT};font-size:14px;font-weight:600;color:{fg};">'
            f'{esc(title)}</p>\n') if title else ""
    return (
        f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" '
        f'style="margin:8px 0 20px;">\n<tr><td style="background:{bg};border-left:3px solid {bar};'
        f'border-radius:6px;padding:12px 16px;">\n{head}'
        f'<div style="font-family:{FONT};font-size:14px;line-height:1.55;color:{fg};">{inner_html}</div>\n'
        f'</td></tr></table>\n'
    )


def bullet_list(items_html: Iterable[str]) -> str:
    lis = "".join(
        f'<li style="margin:0 0 6px;font-family:{FONT};font-size:15px;line-height:1.55;color:{BODY};">{i}</li>\n'
        for i in items_html
    )
    return f'<ul style="margin:0 0 16px;padding:0 0 0 20px;">\n{lis}</ul>\n'


def code_box(code: str) -> str:
    """Large, centred one-time code."""
    return (
        f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="margin:8px 0 20px;">\n'
        f'<tr><td align="center" style="background:#f9fafb;border:1px solid {BORDER};border-radius:8px;padding:20px 12px;">\n'
        f'<div style="font-family:{MONO};font-size:32px;font-weight:700;letter-spacing:8px;color:{TEXT};">{esc(code)}</div>\n'
        f'</td></tr></table>\n'
    )


def signature(name_html: str) -> str:
    return (f'<p style="margin:24px 0 0;font-family:{FONT};font-size:15px;line-height:1.6;color:{BODY};">'
            f'Best regards,<br>\n<span style="color:{TEXT};font-weight:600;">{name_html}</span></p>\n')


def text_to_html(text: str) -> str:
    """Plain text -> escaped HTML paragraphs with clickable links."""
    blocks = re.split(r"\n\s*\n", (text or "").strip())
    url_re = re.compile(r"(https?://[^\s<>\"]+)")
    out = []
    for b in blocks:
        safe = esc(b)
        safe = url_re.sub(lambda m: link(_html.unescape(m.group(1))), safe)
        out.append(paragraph(safe.replace("\n", "<br>\n")))
    return "".join(out)


# ---- Page ----------------------------------------------------------------
DEFAULT_FOOTER_NOTE = "You received this email because of activity on your PRISM account."


def render_email(
    title: str,
    body_html: str,
    button_text: Optional[str] = None,
    button_url: Optional[str] = None,
    preheader: str = "",
    footer_note: str = "",
    eyebrow: str = "",
) -> str:
    """Wrap body_html in the shared PRISM / ApexNeural layout.

    title / eyebrow / preheader / footer_note are plain text (escaped here).
    body_html is trusted HTML: escape user values before putting them in.
    """
    logo = logo_url()
    if logo:
        brand = (f'<img src="{esc(logo)}" width="128" height="128" alt="ApexNeural" '
                 f'style="display:block;width:128px;height:128px;border:0;outline:none;text-decoration:none;'
                 f'margin:0 auto;color:#ffffff;font-family:{FONT};font-size:16px;font-weight:600;">')
    else:
        brand = (f'<span style="font-family:{FONT};font-size:18px;font-weight:600;letter-spacing:0.2em;'
                 f'color:#ffffff;">APEXNEURAL</span>')

    cta = ""
    if button_text and button_url:
        cta = f'<div style="margin:24px 0 8px;">\n{button(button_text, button_url)}</div>\n'

    eyebrow_html = (f'<p style="margin:0 0 8px;font-family:{FONT};font-size:12px;font-weight:600;'
                    f'letter-spacing:0.08em;text-transform:uppercase;color:{PRIMARY};">{esc(eyebrow)}</p>\n'
                    ) if eyebrow else ""

    note = esc(footer_note or DEFAULT_FOOTER_NOTE)
    pre = esc(preheader)

    return f"""<!DOCTYPE html>
<html lang="en" xmlns="http://www.w3.org/1999/xhtml">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta http-equiv="X-UA-Compatible" content="IE=edge">
<meta name="color-scheme" content="light">
<meta name="supported-color-schemes" content="light">
<title>{esc(title)}</title>
<style>
@media only screen and (max-width: 620px) {{
  .px {{ padding-left: 20px !important; padding-right: 20px !important; }}
  .outer {{ padding: 12px 8px !important; }}
  .title {{ font-size: 20px !important; }}
}}
</style>
</head>
<body style="margin:0;padding:0;background:{BG};-webkit-text-size-adjust:100%;-ms-text-size-adjust:100%;">
<div style="display:none;max-height:0;overflow:hidden;opacity:0;mso-hide:all;font-size:1px;line-height:1px;color:{BG};">{pre}&#8203;&nbsp;&#8203;&nbsp;&#8203;&nbsp;</div>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="{BG}" style="background:{BG};">
<tr><td align="center" class="outer" style="padding:32px 16px;">
<!--[if mso]><table role="presentation" width="600" cellpadding="0" cellspacing="0" border="0"><tr><td><![endif]-->
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="max-width:600px;width:100%;border-collapse:separate;">
<tr><td align="center" bgcolor="{HEADER_BG}" style="background:{HEADER_BG};border-radius:12px 12px 0 0;padding:4px 24px;">
{brand}
</td></tr>
<tr><td class="px" bgcolor="{CARD}" style="background:{CARD};padding:36px 40px 32px;border-left:1px solid {BORDER};border-right:1px solid {BORDER};">
{eyebrow_html}<h1 class="title" style="margin:0 0 20px;font-family:{FONT};font-size:22px;line-height:1.3;font-weight:700;color:{TEXT};">{esc(title)}</h1>
{body_html}{cta}</td></tr>
<tr><td class="px" bgcolor="#fafafa" style="background:#fafafa;padding:20px 40px;border:1px solid {BORDER};border-radius:0 0 12px 12px;">
<p style="margin:0 0 4px;font-family:{FONT};font-size:12px;line-height:1.5;color:{MUTED};font-weight:600;">Sent by PRISM - ApexNeural</p>
<p style="margin:0;font-family:{FONT};font-size:12px;line-height:1.5;color:{MUTED};">{note}</p>
<p style="margin:8px 0 0;font-family:{FONT};font-size:12px;line-height:1.5;color:{MUTED};">For any issues, contact <a href="mailto:{esc(support_email())}" style="color:{PRIMARY};text-decoration:underline;">{esc(support_email())}</a></p>
</td></tr>
</table>
<!--[if mso]></td></tr></table><![endif]-->
</td></tr>
</table>
</body>
</html>
"""
