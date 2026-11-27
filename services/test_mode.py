"""
Local test mode helpers (OFF by default; production behaviour is unchanged).

EMAIL_DRY_RUN=1      -> every smtplib.SMTP connection is replaced by a fake that writes
                        the email to ./outbox/*.eml instead of sending it.
STORAGE_MODE=local   -> S3 calls go to a local folder (./local_s3) instead of AWS.
                        Files are served at {BACKEND_URL}/local-s3/<key>.
"""
import os
import time
import uuid
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
OUTBOX_DIR = _BACKEND_DIR / "outbox"
_REAL_SMTP = None  # the real smtplib.SMTP, kept only for EMAIL_REAL_RECIPIENTS (local testing)
LOCAL_S3_DIR = _BACKEND_DIR / "local_s3"


def email_dry_run() -> bool:
    return os.getenv("EMAIL_DRY_RUN", "").strip().lower() in ("1", "true", "yes")


def local_storage() -> bool:
    return os.getenv("STORAGE_MODE", "").strip().lower() == "local"


class _FakeSMTP:
    """Drop-in stand-in for smtplib.SMTP that saves messages to disk."""

    def __init__(self, *args, **kwargs):
        OUTBOX_DIR.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def ehlo(self, *a, **k):
        return (250, b"ok")

    def starttls(self, *a, **k):
        return (220, b"ok")

    def login(self, *a, **k):
        return (235, b"ok")

    def _save(self, to_addrs, raw: str):
        if isinstance(to_addrs, (list, tuple)):
            to_addrs = ",".join(to_addrs)
        safe_to = "".join(c if c.isalnum() or c in "@._-" else "_" for c in str(to_addrs))[:80]
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{safe_to}_{uuid.uuid4().hex[:6]}.eml"
        (OUTBOX_DIR / name).write_text(raw, encoding="utf-8", errors="replace")
        print(f"📭 [EMAIL_DRY_RUN] saved email to outbox/{name}")

    def send_message(self, msg, from_addr=None, to_addrs=None, *a, **k):
        to = to_addrs or msg.get("To", "unknown")
        raw = msg.as_string()
        self._save(to, raw)
        _send_real_if_allowed(to, raw)
        return {}

    def sendmail(self, from_addr, to_addrs, msg, *a, **k):
        raw = msg if isinstance(msg, str) else msg.decode("utf-8", "replace")
        self._save(to_addrs, raw)
        _send_real_if_allowed(to_addrs, raw)
        return {}

    def quit(self):
        return (221, b"bye")

    def close(self):
        pass


def _allowed_real_recipients() -> set:
    return {x.strip().lower() for x in os.getenv("EMAIL_REAL_RECIPIENTS", "").split(",") if x.strip()}


def _send_real_if_allowed(to_addrs, raw: str) -> None:
    """Local testing only: ALSO really send the email, but only to addresses listed in
    EMAIL_REAL_RECIPIENTS (sent with REAL_FROM_EMAIL / REAL_EMAIL_PASSWORD). Everyone else
    stays in the outbox. Does nothing unless EMAIL_REAL_RECIPIENTS is set."""
    allowed = _allowed_real_recipients()
    if not allowed:
        return
    import re
    import email as email_lib
    from email import policy
    from email.mime.image import MIMEImage
    if isinstance(to_addrs, str):
        to_addrs = [x for x in re.split(r"[,;]", to_addrs)]
    targets = sorted({str(t).strip().lower() for t in (to_addrs or []) if str(t).strip().lower() in allowed})
    if not targets:
        return
    sender, password = os.getenv("REAL_FROM_EMAIL"), os.getenv("REAL_EMAIL_PASSWORD")
    host, port = os.getenv("REAL_SMTP_SERVER") or "smtp.gmail.com", int(os.getenv("REAL_SMTP_PORT") or 587)
    if not sender or not password:
        print("📭 [EMAIL_REAL_RECIPIENTS] REAL_FROM_EMAIL / REAL_EMAIL_PASSWORD missing - not sent")
        return
    msg = email_lib.message_from_string(raw, policy=policy.default)
    display = str(msg.get("From") or "").split("<")[0].strip().strip('"') or "PRISM"
    del msg["From"]
    msg["From"] = f"{display} <{sender}>"
    # The logo URL points at this machine (localhost) - embed it so it shows in the inbox.
    logo = Path(os.getenv("EMAIL_LOGO_FILE") or (_BACKEND_DIR.parent / "frontend-prism" / "public" / "brand" / "apexneural-logo.jpg"))
    try:
        html_part = next((p for p in msg.walk() if p.get_content_type() == "text/html"), None)
        if html_part is not None and logo.exists() and "apexneural-logo.jpg" in html_part.get_content():
            html = re.sub(r'src="[^"]*apexneural-logo\.jpg"', 'src="cid:prismlogo"', html_part.get_content())
            html_part.set_content(html, subtype="html")
            html_part.make_related()
            html_part.add_related(logo.read_bytes(), maintype="image", subtype="jpeg", cid="<prismlogo>")
    except Exception as e:  # never block the email because of the logo
        print(f"📭 [EMAIL_REAL_RECIPIENTS] logo embed skipped: {e}")
    try:
        with _REAL_SMTP(host, port, timeout=30) as server:
            server.starttls()
            server.login(sender, password)
            server.sendmail(sender, targets, msg.as_string())
        print(f"📧 [EMAIL_REAL_RECIPIENTS] really sent to {', '.join(targets)}")
    except Exception as e:
        print(f"📭 [EMAIL_REAL_RECIPIENTS] real send failed: {e}")


def install_email_dry_run():
    """Patch smtplib so no real email can leave this machine."""
    if not email_dry_run():
        return
    import smtplib
    global _REAL_SMTP
    _REAL_SMTP = smtplib.SMTP  # kept only for EMAIL_REAL_RECIPIENTS
    smtplib.SMTP = _FakeSMTP
    smtplib.SMTP_SSL = _FakeSMTP
    print("📭 EMAIL_DRY_RUN is ON: emails are saved to ./outbox and NOT sent")
    if _allowed_real_recipients():
        print(f"📧 EMAIL_REAL_RECIPIENTS: these addresses ALSO get the real email: {', '.join(sorted(_allowed_real_recipients()))}")


class _Body:
    def __init__(self, data: bytes):
        self._data = data

    def read(self):
        return self._data


class FakeS3Client:
    """Tiny subset of the boto3 S3 client used by services/s3_service.py."""

    def _path(self, key: str) -> Path:
        p = (LOCAL_S3_DIR / key).resolve()
        if not str(p).startswith(str(LOCAL_S3_DIR.resolve())):
            raise ValueError("invalid key")
        return p

    def put_object(self, Bucket, Key, Body, **kwargs):
        p = self._path(Key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(Body if isinstance(Body, (bytes, bytearray)) else Body.read())
        return {}

    def get_object(self, Bucket, Key, **kwargs):
        p = self._path(Key)
        if not p.exists():
            raise FileNotFoundError(Key)
        return {"Body": _Body(p.read_bytes())}

    def delete_object(self, Bucket, Key, **kwargs):
        p = self._path(Key)
        if p.exists():
            p.unlink()
        return {}

    def generate_presigned_url(self, ClientMethod, Params=None, ExpiresIn=3600, **kwargs):
        backend = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
        return f"{backend}/local-s3/{(Params or {}).get('Key', '')}"


# ---------------------------------------------------------------------------
# SAFE_TEST_MODE=1 -> hard network lock: only this machine can be contacted.
# Google (Calendar/Meet), LinkedIn, Salesforce, OpenAI, SMTP, S3 ... are all blocked,
# and every blocked attempt is logged to ./blocked_network.log for review.
# ---------------------------------------------------------------------------
BLOCKED_LOG = _BACKEND_DIR / "blocked_network.log"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def safe_test_mode() -> bool:
    return os.getenv("SAFE_TEST_MODE", "").strip().lower() in ("1", "true", "yes")


def install_network_guard():
    if not safe_test_mode():
        return
    import socket
    import traceback
    real_getaddrinfo = socket.getaddrinfo

    def guarded_getaddrinfo(host, *args, **kwargs):
        h = host.decode() if isinstance(host, bytes) else str(host)
        allowed = {x.strip() for x in os.getenv("SAFE_TEST_ALLOW_HOSTS", "").split(",") if x.strip()}
        if h in _LOCAL_HOSTS or h.startswith("127.") or h in allowed:
            return real_getaddrinfo(host, *args, **kwargs)
        caller = "".join(traceback.format_stack(limit=8)[:-1]).strip().splitlines()
        where = next((l.strip() for l in reversed(caller) if "backend-prism" in l and "test_mode" not in l), "")
        with open(BLOCKED_LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} BLOCKED {h} :: {where}\n")
        raise OSError(f"SAFE_TEST_MODE: network access to {h} is blocked")

    socket.getaddrinfo = guarded_getaddrinfo
    print("🔒 SAFE_TEST_MODE is ON: all non-local network access is blocked and logged")
