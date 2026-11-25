"""
Reliable contact extraction from resumes (email + phone).

Email correctness is critical (every update and interview link is sent there), so:
- Extraction is rule-based (regex) over the resume text AND the hidden links inside the
  file (PDF link annotations / DOCX hyperlinks: mailto:, tel:).
- Common PDF text artefacts are repaired ("name @ gmail . com", "mailto:", line breaks).
- An AI-suggested email is only accepted if it literally appears in the resume text,
  so the AI can never invent an address.
"""
from __future__ import annotations

import io
import re
from typing import Dict, List, Optional, Tuple

EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])([A-Za-z0-9](?:[A-Za-z0-9._%+\-]{0,62}[A-Za-z0-9_])?@"
    r"[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?)*"
    r"\.[A-Za-z]{2,24})(?![A-Za-z0-9\-])"
)

# Placeholder / template addresses that are never the candidate's own
_JUNK_EMAIL_PARTS = ("example.com", "example.org", "domain.com", "email.com", "yourname", "yourmail",
                     "sentry.io", "@xyz.com", "noreply", "no-reply")
_FILE_EXT_TLDS = {"png", "jpg", "jpeg", "gif", "pdf", "doc", "docx", "svg", "webp"}


def _repair_text(text: str) -> str:
    """Fix typical PDF-extraction artefacts around emails."""
    t = text.replace(" ", " ").replace("​", "")
    t = re.sub(r"mailto:\s*", " ", t, flags=re.I)
    # "john.doe @ gmail . com" / "john.doe@ gmail.com" / "john.doe @gmail .com"
    t = re.sub(r"\s*@\s*", "@", t)
    t = re.sub(r"(@[A-Za-z0-9\-]+)\s*\.\s*([A-Za-z]{2,24})\b", r"\1.\2", t)
    t = re.sub(r"(@[A-Za-z0-9\-]+\.[A-Za-z0-9\-]+)\s*\.\s*([A-Za-z]{2,24})\b", r"\1.\2", t)
    # obfuscations: name [at] gmail [dot] com, name(at)gmail(dot)com
    t = re.sub(r"\s*[\[\(\{]\s*at\s*[\]\)\}]\s*", "@", t, flags=re.I)
    t = re.sub(r"\s*[\[\(\{]\s*dot\s*[\]\)\}]\s*", ".", t, flags=re.I)
    return t


def _clean_email(e: str) -> str:
    return e.strip().strip(".,;:()[]<>\"'").lower()


def is_valid_email(e: str) -> bool:
    if not e or len(e) > 254 or e.count("@") != 1:
        return False
    if not EMAIL_RE.fullmatch(e):
        return False
    local, domain = e.rsplit("@", 1)
    if ".." in e or local.startswith(".") or local.endswith("."):
        return False
    tld = domain.rsplit(".", 1)[-1].lower()
    if tld in _FILE_EXT_TLDS:  # e.g. "logo@2x.png"
        return False
    return not any(j in e.lower() for j in _JUNK_EMAIL_PARTS)


_LABEL_WORDS = {"email", "e-mail", "mail", "id", "contact", "gmail", "at", "is", "me", "to", "or", "and", "|", "-", ":"}


def find_emails(text: str, with_flags: bool = False):
    """
    All valid emails in reading order (deduplicated).
    with_flags=True returns [(email, ambiguous)], where ambiguous means the text right before
    the email looks like a broken-off part of the address (e.g. "ravi kumar@gmail.com").
    """
    seen, out = set(), []
    repaired = _repair_text(text or "")
    for m in EMAIL_RE.finditer(repaired):
        e = _clean_email(m.group(1))
        if not is_valid_email(e) or e in seen:
            continue
        seen.add(e)
        before = repaired[max(0, m.start() - 30): m.start()]
        ambiguous = False
        if before.endswith(" ") or before.endswith("	"):
            prev = before.rstrip().split()[-1] if before.strip() else ""
            prev_clean = prev.strip(":|,;()[]").lower()
            if prev and re.fullmatch(r"[A-Za-z0-9._\-]{1,30}", prev) and prev_clean not in _LABEL_WORDS:
                ambiguous = True
        out.append((e, ambiguous))
    return out if with_flags else [e for e, _ in out]


# ------------------------------------------------------------------ phone

_PHONE_CANDIDATE_RE = re.compile(r"(?:\(?(?:\+|00)\s?\d{1,3}\)?[\s\-.]?)?(?:\(?\d{2,5}\)?[\s\-.]?){2,5}\d{2,5}")
_YEAR_RANGE_RE = re.compile(r"^(19|20)\d{2}\s*[-–]\s*(19|20)\d{2}$")


def _normalize_phone(raw: str) -> Optional[str]:
    raw = raw.strip()
    if _YEAR_RANGE_RE.match(raw):
        return None
    raw = raw.lstrip("(").replace(")", " ")
    has_plus = raw.startswith("+") or raw.startswith("00")
    digits = re.sub(r"\D", "", raw)
    if raw.startswith("00"):
        digits = digits[2:]
    # India first (most candidates): 10 digits starting 6-9, optional 0 / 91 prefix
    if len(digits) == 10 and digits[0] in "6789":
        return "+91 " + digits[:5] + " " + digits[5:]
    if len(digits) == 11 and digits[0] == "0" and digits[1] in "6789":
        return "+91 " + digits[1:6] + " " + digits[6:]
    if len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
        return "+91 " + digits[2:7] + " " + digits[7:]
    # International numbers must carry an explicit country code to avoid matching IDs/dates
    if has_plus and 8 <= len(digits) <= 15:
        return "+" + digits
    return None


_LANDLINE_WORDS = ("office", "landline", "fax", "tel. off", "work:", "res:")
_INDIA_LANDLINE_RE = re.compile(r"^(?:\(?(?:\+|00)?\s?91\)?[\s\-.]?|0)\(?\d{2,4}\)?[\s\-.]+\d{6,8}$")


def find_phones(text: str) -> List[str]:
    """Phones in reading order; mobile numbers first, office/landline numbers last."""
    seen, mobiles, others = set(), [], []
    text = text or ""
    for m in _PHONE_CANDIDATE_RE.finditer(text):
        raw = m.group(0).strip()
        p = _normalize_phone(raw)
        if not p or p in seen:
            continue
        seen.add(p)
        # only the label text that belongs to THIS number (stop at neighbouring digits)
        before = re.split(r"\d", text[max(0, m.start() - 20): m.start()])[-1].lower()
        after = re.split(r"\d", text[m.end(): m.end() + 14])[0].lower()
        before_label = before if before.strip().endswith(":") else ""   # "Office: +91 ..."
        if any(w in before_label or w in after for w in _LANDLINE_WORDS) or _INDIA_LANDLINE_RE.match(raw):
            others.append(p)
        else:
            mobiles.append(p)
    return mobiles + others


# ------------------------------------------------------------------ hidden links in files

def links_from_file(data: bytes, filename: str) -> List[str]:
    """URIs embedded in the document (mailto:/tel: links behind icons or text)."""
    name = (filename or "").lower()
    uris: List[str] = []
    try:
        if name.endswith(".pdf") or data[:4] == b"%PDF":
            import PyPDF2
            reader = PyPDF2.PdfReader(io.BytesIO(data))
            for page in reader.pages[:5]:
                annots = page.get("/Annots") or []
                for a in annots:
                    try:
                        obj = a.get_object()
                        action = obj.get("/A") or {}
                        uri = action.get("/URI") if hasattr(action, "get") else None
                        if uri:
                            uris.append(str(uri))
                    except Exception:
                        continue
        elif name.endswith(".docx") or data[:2] == b"PK":
            from docx import Document
            doc = Document(io.BytesIO(data))
            for rel in doc.part.rels.values():
                if "hyperlink" in rel.reltype and rel.is_external:
                    uris.append(str(rel.target_ref))
    except Exception:
        pass
    return uris


def extract_contacts(text: str, file_bytes: Optional[bytes] = None, filename: str = "",
                     ai_email: str = "", ai_phone: str = "") -> Dict[str, Optional[str]]:
    """
    Returns {"email", "phone", "email_source"}.
    Priority: email in the top of the resume text > mailto: link > anywhere in text >
    AI suggestion that is literally present in the text.
    """
    text = text or ""
    head = text[:1500]
    emails_head = find_emails(head)
    emails_all = find_emails(text)
    flags = dict(find_emails(text, with_flags=True))
    compact_text = re.sub(r"\s+", "", _repair_text(text)).lower()
    ai_clean = _clean_email(ai_email or "")
    ai_ok = is_valid_email(ai_clean) and ai_clean in compact_text
    link_emails, link_phones = [], []
    if file_bytes:
        for uri in links_from_file(file_bytes, filename):
            u = uri.strip()
            if u.lower().startswith("mailto:"):
                e = _clean_email(u[7:].split("?")[0])
                if is_valid_email(e):
                    link_emails.append(e)
            elif u.lower().startswith("tel:"):
                p = _normalize_phone(u[4:])
                if p:
                    link_phones.append(p)

    email, source = None, None
    if emails_head:
        email, source = emails_head[0], "resume_text"
    elif link_emails:
        email, source = link_emails[0], "resume_link"
    elif emails_all:
        email, source = emails_all[0], "resume_text"
    elif ai_ok:
        email, source = ai_clean, "ai_verified"

    # The address might have been cut by a stray space ("ravi kumar@x.com" -> "kumar@x.com").
    # Use the AI reading only when it is the longer, literally-present version of the same address.
    if email and flags.get(email) and source == "resume_text":
        if ai_ok and ai_clean != email and ai_clean.endswith(email):
            email, source = ai_clean, "ai_verified"
        elif not ai_ok:
            source = "resume_text_uncertain"

    phones = find_phones(head) or link_phones or find_phones(text)
    phone = phones[0] if phones else None
    if not phone and ai_phone:
        p = _normalize_phone(ai_phone)
        if p and re.sub(r"\D", "", p)[-10:] in re.sub(r"\D", "", text):
            phone = p
    return {"email": email, "phone": phone, "email_source": source}


def guess_name(text: str, email: Optional[str] = None) -> str:
    """Fallback candidate name: first short line of letters at the top of the resume."""
    for line in (text or "").splitlines()[:8]:
        s = line.strip()
        if 2 <= len(s) <= 40 and re.fullmatch(r"[A-Za-z][A-Za-z .'\-]+", s) and len(s.split()) <= 4:
            if s.lower() not in ("resume", "curriculum vitae", "cv", "profile", "contact"):
                return s.title() if s.isupper() else s
    if email:
        local = re.sub(r"[\d_]+", " ", email.split("@")[0]).replace(".", " ").strip()
        if local:
            return local.title()
    return ""
