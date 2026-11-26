"""
PRISM production preflight check - run on the server before going live:

    python preflight.py

Safe: sends NO email, creates NO meeting, writes NOTHING to the database or S3,
and uses NO OpenAI credits (it only lists models to validate the key).
Exit code 0 = ready, 1 = something must be fixed.
"""
import json
import os
import smtplib
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env", override=True)
results = []


def check(name, ok, fix=""):
    results.append((name, bool(ok), fix))


def env(name):
    return (os.getenv(name) or "").strip()


# 1. required settings
REQUIRED = {
    "MONGO_URL": "database connection",
    "JWT_ACCESS_SECRET": "login tokens", "JWT_REFRESH_SECRET": "login tokens",
    "FROM_EMAIL": "sender address for all emails", "EMAIL_PASSWORD": "email app password",
    "OPENAI_API_KEY": "AI scoring + voice interview",
    "GOOGLE_TOKEN_JSON": "Google Meet links for interviews",
    "AWS_ACCESS_KEY_ID": "resume / recording storage", "AWS_SECRET_ACCESS_KEY": "resume / recording storage",
    "FRONTEND_PUBLIC_URL": "links in emails (e.g. https://prism.apexneural.cloud)",
    "BACKEND_URL": "backend public URL", "CORS_ORIGINS": "website allowed to call the API",
}
for k, why in REQUIRED.items():
    check(f"setting {k} is set", env(k), f"set {k} ({why})")
for k in ("JWT_ACCESS_SECRET", "JWT_REFRESH_SECRET"):
    check(f"{k} is long enough", len(env(k)) >= 32, f"use a random secret of 32+ characters for {k}")

# 2. test-only settings must be OFF in production
for k in ("EMAIL_DRY_RUN", "STORAGE_MODE", "SAFE_TEST_MODE", "SAFE_TEST_ALLOW_HOSTS", "OPENAI_BASE_URL", "OPENAI_MAX_CALLS"):
    check(f"test-only setting {k} is NOT set", not env(k), f"remove {k} from the production .env")
fe = env("FRONTEND_PUBLIC_URL") or env("FRONTEND_URL")
check("email links do not point to localhost", fe and "localhost" not in fe, "set FRONTEND_PUBLIC_URL to the real website URL")

# 3. database
try:
    from pymongo import MongoClient
    MongoClient(env("MONGO_URL"), serverSelectionTimeoutMS=5000).admin.command("ping")
    check("database reachable", True)
except Exception as e:
    check("database reachable", False, f"MongoDB: {str(e)[:120]}")

# 4. email login (no email is sent)
try:
    server = smtplib.SMTP(env("SMTP_SERVER") or "smtp.gmail.com", int(env("SMTP_PORT") or 587), timeout=15)
    server.starttls()
    server.login(env("FROM_EMAIL"), env("EMAIL_PASSWORD"))
    server.quit()
    check("email account login works", True)
except Exception as e:
    check("email account login works", False, f"SMTP: {str(e)[:120]}")

# 5. S3 storage (read-only)
try:
    import boto3
    region = env("AWS_REGION") or "ap-south-2"
    bucket = env("S3_BUCKET_NAME") or "prism-bucket-10"
    boto3.client("s3", region_name=region, aws_access_key_id=env("AWS_ACCESS_KEY_ID"),
                 aws_secret_access_key=env("AWS_SECRET_ACCESS_KEY")).head_bucket(Bucket=bucket)
    check(f"S3 bucket '{bucket}' reachable", True)
except Exception as e:
    check("S3 bucket reachable", False, f"S3: {str(e)[:120]}")

# 6. OpenAI key valid (listing models costs nothing)
try:
    import httpx
    r = httpx.get("https://api.openai.com/v1/models", headers={"Authorization": f"Bearer {env('OPENAI_API_KEY')}"}, timeout=15)
    ids = {m.get("id") for m in r.json().get("data", [])} if r.status_code == 200 else set()
    check("OpenAI key is valid", r.status_code == 200, f"OpenAI answered {r.status_code}: {r.text[:120]}")
    model = env("OPENAI_REALTIME_MODEL") or "gpt-realtime"
    check(f"voice model '{model}' available to this key", r.status_code == 200 and model in ids,
          "enable the realtime model for this OpenAI project")
    check("NOTE: OpenAI credit balance cannot be checked for free - confirm it on platform.openai.com/settings/organization/billing", True)
except Exception as e:
    check("OpenAI key is valid", False, f"OpenAI: {str(e)[:120]}")

# 7. Google Meet token can refresh (no meeting is created)
try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    data = json.loads(env("GOOGLE_TOKEN_JSON") or "{}")
    creds = Credentials.from_authorized_user_info(data, ["https://www.googleapis.com/auth/meetings.space.created"])
    creds.refresh(Request())
    check("Google Meet token works (refreshed)", creds.valid)
except Exception as e:
    check("Google Meet token works", False, f"Google: {str(e)[:120]}")

# 8. offer letter template (the website sends offers only through generated offer letters)
_here = Path(__file__).parent
_tpl = [Path(env("OFFER_LETTER_TEMPLATE_PATH"))] if env("OFFER_LETTER_TEMPLATE_PATH") else []
_tpl += [_here.parent / "Offer_Letter_Template.docx", _here / "static" / "templates" / "Offer_Letter_Template.docx"]
check("offer letter template found (needed to send offers)", any(t.exists() for t in _tpl),
      "place Offer_Letter_Template.docx in backend/static/templates/ or set OFFER_LETTER_TEMPLATE_PATH")

# 9. AI alert email target
check(f"AI-down alerts go to {env('AI_ALERT_EMAIL') or 'akshaay.kg@apexneural.com'}", True)

print("\nPRISM PREFLIGHT\n" + "=" * 60)
for name, ok, fix in results:
    print(("  OK    " if ok else "  FIX   ") + name + ("" if ok else f"\n        -> {fix}"))
bad = [r for r in results if not r[1]]
print("=" * 60 + ("\nREADY FOR PRODUCTION" if not bad else f"\n{len(bad)} item(s) to fix before going live"))
sys.exit(1 if bad else 0)
