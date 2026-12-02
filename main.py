from fastapi import FastAPI, HTTPException, Body, Depends, status, File, UploadFile, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, EmailStr, Field, AliasChoices
from typing import Optional, Dict, Any, Literal, List, Tuple
import os
import asyncio
from pymongo import ReturnDocument
import json
import base64
import shutil
from pathlib import Path
from urllib.parse import urlparse, urlencode
import html as html_module
from dotenv import load_dotenv
from datetime import datetime, timedelta
import random
import motor.motor_asyncio
import uuid
import tempfile
import io
import PyPDF2
import requests
import pytz
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from docx import Document
from docx.shared import Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx2pdf import convert as docx2pdf_convert

# Import services
from services.email_service import send_demo_request_email, send_interview_form_email, send_interview_feedback_form_email
from services.calendar_service import get_group_free_slots
from services.auth import (
    get_password_hash, verify_password,
    create_access_token, create_refresh_token, verify_token
)
from services.auth_models import (
    UserSignup, UserLogin, OTPVerify, PasswordReset,
    TokenResponse, RefreshTokenRequest
)
from services.otp_service import generate_otp, store_otp, verify_otp
from services.resume_parser import ResumeParser
from services.comparator_agent import ComparatorAgent
from services.payments import create_payment_order, capture_payment_order
from services.razorpay_service import create_razorpay_order, verify_razorpay_signature
from services.linkedin_service import (
    save_social_credential,
    get_active_access_token,
    get_social_credential,
    is_token_expired,
    post_to_linkedin,
    post_to_linkedin_with_document,
)
from services.salesforce_service import (
    save_salesforce_credential,
    get_salesforce_credential,
    delete_salesforce_credential,
    refresh_salesforce_token,
    ensure_prism_object_and_push,
    ensure_prism_object_and_update,
    SALESFORCE_AUTH_URL,
    SALESFORCE_TOKEN_URL,
)
from services.s3_service import (
    upload_bytes_to_s3,
    upload_file_to_s3,
    download_from_s3_url,
    delete_from_s3_url,
    is_s3_url,
    to_object_url,
    generate_presigned_url,
    get_bucket_name,
)
from services.unified_eye_face_tracker import process_video as face_eye_process_video

# Load environment variables
backend_dir = Path(__file__).parent
env_path = backend_dir / ".env"
print(f"🔍 Loading .env from: {env_path}")

if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=True)
    print("✅ .env file loaded successfully")
else:
    load_dotenv()

# Local test mode (no-op unless EMAIL_DRY_RUN / STORAGE_MODE=local are set)
from services.test_mode import install_email_dry_run, local_storage, LOCAL_S3_DIR, install_network_guard
install_network_guard()
install_email_dry_run()

# MongoDB Connection
MONGO_URL = os.getenv("MONGO_URL")
if not MONGO_URL:
    raise ValueError("MONGO_URL not found in environment variables")

print(f"🔍 Connecting to MongoDB...")

client = motor.motor_asyncio.AsyncIOMotorClient(MONGO_URL)
db = client["prism_db"]
users_collection = db["users"]
user_data_collection = db["user_data"]
organization_data_collection = db["organization_data"]
organization_teams_collection = db["organization_teams"]
organization_members_collection = db["organization_members"]
open_jobs_collection = db["open-jobs"]
ongoing_jobs_collection = db["ongoing-jobs"]
closed_jobs_collection = db["closed-jobs"]
job_applied_collection = db["job-applied"]
refresh_tokens_collection = db["refresh_tokens"]
interview_webhook_collection = db["interview_webhooks"]
interview_feedback_collection = db["interview-feedback"]
offer_webhook_collection = db["offer_webhooks"]
review_requests_collection = db["review_requests"]
payments_collection = db["payments"]

# Initialize PayPal for apex framework (after environment variables are loaded)
# Note: Since we use MongoDB (not PostgreSQL), apex Client won't work
# We'll use a PostgreSQL connection string just for apex Client initialization
# The actual database operations use MongoDB directly
try:
    from services.payments import set_payment_client
    
    # Initialize PayPal client from environment variables
    paypal_client_id = os.getenv("PAYPAL_CLIENT_ID")
    paypal_client_secret = os.getenv("PAYPAL_CLIENT_SECRET")
    paypal_mode = os.getenv("PAYPAL_MODE", "sandbox")
    
    print(f"🔍 [PAYPAL INIT] Checking PayPal credentials...")
    print(f"🔍 [PAYPAL INIT] PAYPAL_CLIENT_ID: {'SET' if paypal_client_id else 'NOT SET'}")
    print(f"🔍 [PAYPAL INIT] PAYPAL_CLIENT_SECRET: {'SET' if paypal_client_secret else 'NOT SET'}")
    print(f"🔍 [PAYPAL INIT] PAYPAL_MODE: {paypal_mode}")
    
    # Ensure PayPal environment variables are set in os.environ (apex reads directly from os.environ)
    if paypal_client_id:
        os.environ["PAYPAL_CLIENT_ID"] = paypal_client_id
    if paypal_client_secret:
        os.environ["PAYPAL_CLIENT_SECRET"] = paypal_client_secret
    if paypal_mode:
        os.environ["PAYPAL_MODE"] = paypal_mode
    
    if paypal_client_id and paypal_client_secret:
        # Try to create apex Client with a dummy PostgreSQL URL (apex needs SQL database)
        # We won't actually use this database - we just need the client for PayPal
        try:
            from apex.payments import set_client
            from apex.client import Client
            
            # Use a dummy PostgreSQL URL (apex Client requires SQL database)
            # This is just for initialization - we use MongoDB for actual data
            # The Client won't actually connect since we don't use it for DB operations
            dummy_postgres_url = "postgresql+asyncpg://dummy:dummy@localhost:5432/dummy"
            print(f"🔍 [PAYPAL INIT] Creating apex Client with dummy PostgreSQL URL...")
            apex_client = Client(
                database_url=dummy_postgres_url,
                secret_key=os.getenv("JWT_ACCESS_SECRET", "default-secret")
            )
            print(f"🔍 [PAYPAL INIT] Apex Client created successfully")
            set_client(apex_client)
            set_payment_client(apex_client)
            print("✅ PayPal client initialized via apex framework")
            print(f"   PayPal Mode: {paypal_mode}")
            print(f"   Client ID: {paypal_client_id[:10]}...")
        except Exception as client_error:
            # If Client creation fails (e.g., no PostgreSQL), create a minimal mock
            print(f"⚠️ [PAYPAL INIT] Could not create apex Client (expected with MongoDB): {client_error}")
            print("   Creating minimal client for PayPal operations...")
            
            class MinimalPayPalClient:
                """Minimal client object for PayPal when apex Client can't be used"""
                pass
            
            minimal_client = MinimalPayPalClient()
            set_payment_client(minimal_client)
            print("✅ PayPal credentials configured (minimal client mode)")
            print(f"   PayPal Mode: {paypal_mode}")
            print(f"   Client ID: {paypal_client_id[:10]}...")
            print("   Note: PayPal will use credentials from environment variables")
    else:
        print("❌ ERROR: PAYPAL_CLIENT_ID and PAYPAL_CLIENT_SECRET not set. Payment features will not work.")
        print("   Please check your .env file at: backend/.env")
        print("   Required variables: PAYPAL_CLIENT_ID, PAYPAL_CLIENT_SECRET, PAYPAL_MODE")
except Exception as e:
    print(f"❌ ERROR: Failed to initialize PayPal: {e}")
    import traceback
    traceback.print_exc()

# FastAPI app
app = FastAPI(
    title="PRISM API - Complete Backend",
    version="2.0.0",
    description="Unified backend with Authentication, User Profiles, and Demo Requests"
)

# CORS - Configurable via environment variable
CORS_ORIGINS_STR = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173,http://localhost:5173,https://prism.apexneural.cloud")
# Accept both "a,b" and '["a","b"]' (the apex payments library requires the JSON form)
try:
    _parsed_origins = json.loads(CORS_ORIGINS_STR)
    CORS_ORIGINS = [str(o).strip() for o in _parsed_origins if str(o).strip()] if isinstance(_parsed_origins, list) else []
except (ValueError, TypeError):
    CORS_ORIGINS = [origin.strip() for origin in CORS_ORIGINS_STR.split(",") if origin.strip()]
print(f"🔍 CORS allowed origins: {CORS_ORIGINS}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_frontend_base_url() -> str:
    """
    Base URL for shareable links (emails, AI interview, payments, invites, etc.).
    Prefer FRONTEND_PUBLIC_URL; else FRONTEND_URL; else localhost.
    If the result is localhost but BACKEND_URL is a production URL, derive frontend from BACKEND_URL
    (e.g. https://prism.backend.apexneural.cloud -> https://prism.apexneural.cloud) so links work in production
    even when FRONTEND_* vars are not passed into the container.
    """
    u = (os.getenv("FRONTEND_PUBLIC_URL") or os.getenv("FRONTEND_URL") or "http://localhost:5173").rstrip("/")
    backend = (os.getenv("BACKEND_URL") or "").strip()
    # If we resolved to localhost but BACKEND_URL looks like production, derive frontend from BACKEND_URL
    if "localhost" in u and backend and "localhost" not in backend:
        try:
            p = urlparse(backend)
            if p.scheme and p.hostname and ".backend." in p.hostname:
                frontend_host = p.hostname.replace(".backend.", ".", 1)
                u = f"{p.scheme}://{frontend_host}"
        except Exception:
            pass
    return u.rstrip("/")


# Log resolved frontend URL at startup (helps verify FRONTEND_PUBLIC_URL / FRONTEND_URL in Docker)
_frontend_base = get_frontend_base_url()
print(f"🔗 Frontend base URL for shareable links: {_frontend_base} (FRONTEND_PUBLIC_URL={bool(os.getenv('FRONTEND_PUBLIC_URL'))}, FRONTEND_URL={bool(os.getenv('FRONTEND_URL'))}, BACKEND_URL={bool(os.getenv('BACKEND_URL'))})")
if "localhost" in _frontend_base:
    print("⚠️ WARNING: Shareable links will use localhost. Set FRONTEND_PUBLIC_URL or FRONTEND_URL, or BACKEND_URL (e.g. https://prism.backend.apexneural.cloud) to derive it.")

# LinkedIn OAuth (org-only) - state stored in memory for callback
oauth_sessions: Dict[str, Dict[str, Any]] = {}
LINKEDIN_CLIENT_ID = os.getenv("LINKEDIN_CLIENT_ID")
LINKEDIN_CLIENT_SECRET = os.getenv("LINKEDIN_CLIENT_SECRET")
LINKEDIN_REDIRECT_URI = os.getenv("LINKEDIN_REDIRECT_URI") or (os.getenv("BACKEND_URL", "").rstrip("/") + "/api/oauth/linkedin/callback")
LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"

# Salesforce OAuth (org-only)
SF_CLIENT_ID = os.getenv("SF_CLIENT_ID")
SF_CLIENT_SECRET = os.getenv("SF_CLIENT_SECRET")
SF_REDIRECT_URI = os.getenv("SF_REDIRECT_URI") or (os.getenv("BACKEND_URL", "").rstrip("/") + "/api/oauth/salesforce/callback")


# Mount Static Files
static_dir = backend_dir / "static"
static_dir.mkdir(exist_ok=True)


def _upload_combined_ai_transcripts_to_s3(
    sections: List[Tuple[str, list]],
    applicant_email: str,
    job_id: str,
) -> Optional[str]:
    """
    Build combined AI transcripts content and upload to S3 only.
    Returns S3 URL or None on failure (e.g. S3 not configured).
    """
    if not sections:
        return None
    try:
        lines = [
            "Previous Rounds – AI Interview Transcripts",
            "=" * 60,
            "",
        ]
        for round_name, transcript in sections:
            lines.append(f"--- {round_name} ---")
            lines.append("")
            for msg in transcript:
                role = msg.get("role", "unknown")
                text = msg.get("text", "")
                ts = msg.get("timestamp", "")
                lines.append(f"[{ts}] {role}: {text}")
            lines.append("")
        content = "\n".join(lines).encode("utf-8")
        url = upload_bytes_to_s3(
            content,
            key_prefix=f"transcripts/{job_id}/{applicant_email.replace('@', '_at_')}",
            file_extension=".txt",
            content_type="text/plain; charset=utf-8",
        )
        return url
    except ValueError as e:
        print(f"⚠️ S3 not configured, transcript not stored: {e}")
        return None
    except Exception as e:
        print(f"⚠️ Error uploading transcript to S3: {e}")
        return None


def _score_label(key: str) -> str:
    """Convert score key to readable label."""
    labels = {
        "technical_configuration": "Technical configuration",
        "technical_customization": "Technical customization",
        "communication_skills": "Communication skills",
        "leadership_abilities": "Leadership abilities",
        "enthusiasm": "Enthusiasm",
        "teamwork": "Teamwork",
        "attitude": "Attitude",
    }
    return labels.get(key, key.replace("_", " ").title())


def _format_one_previous_round(pr: dict, index: int) -> str:
    """Format a single previous round as HTML with all details (scores, notes, outcome, etc.)."""
    round_name = pr.get("round", "Round")
    rtype = pr.get("type", "")
    _outcome_labels = {"proceed": "Cleared - move to next round", "selected": "Selected", "rejected": "Not selected",
                       "reschedule": "Reschedule requested", "final_review": "Final round - HR to decide"}
    outcome = _outcome_labels.get(pr.get("interview_outcome"), pr.get("interview_outcome") or "")
    candidate_attended = pr.get("candidate_attended", "")
    reason = html_module.escape((pr.get("reason") or "")[:2000])
    comments = html_module.escape((pr.get("comments") or "")[:5000])
    interviewer_name = pr.get("interviewer_name", "")
    interviewer_email = pr.get("interviewer_email", "")
    interview_date = pr.get("interview_date", "")
    interview_time = pr.get("interview_time", "")

    parts = [f"<div style=\"margin-bottom: 16px; padding: 12px; background: #f8fafc; border-radius: 8px; border-left: 4px solid #3b82f6;\">"]
    parts.append(f"<p style=\"margin: 0 0 8px 0; font-size: 15px; font-weight: 700; color: #1e40af;\">{index}. {round_name}</p>")

    if rtype == "ai_interview":
        parts.append("<p style=\"margin: 0 0 6px 0; font-size: 13px; color: #64748b;\"><strong>Type:</strong> AI interview</p>")
    if interviewer_name or interviewer_email:
        parts.append(f"<p style=\"margin: 0 0 6px 0; font-size: 13px; color: #475569;\"><strong>Interviewer:</strong> {interviewer_name or 'Info not given'} ({interviewer_email or 'Info not given'})</p>")
    if interview_date or interview_time:
        _when = f"{interview_date or ''} {interview_time or ''}".strip()
        if _when and "IST" not in _when:
            _when += " IST"
        parts.append(f"<p style=\"margin: 0 0 6px 0; font-size: 13px; color: #475569;\"><strong>Date & time:</strong> {_when}</p>")
    if candidate_attended:
        parts.append(f"<p style=\"margin: 0 0 6px 0; font-size: 13px; color: #475569;\"><strong>Candidate attended:</strong> {candidate_attended}</p>")

    if rtype == "ai_interview":
        parts.append("<p style=\"margin: 0 0 8px 0; font-size: 13px; color: #475569;\"><strong>Outcome:</strong> AI-scored - see the AI evaluation in PRISM</p>")
    elif outcome:
        parts.append(f"<p style=\"margin: 0 0 8px 0; font-size: 13px; color: #475569;\"><strong>Outcome:</strong> {html_module.escape(outcome)}</p>")
    if reason:
        parts.append(f"<p style=\"margin: 0 0 8px 0; font-size: 13px; color: #475569;\"><strong>Reason:</strong> {reason}</p>")

    scores = pr.get("scores")
    if scores and isinstance(scores, dict):
        parts.append("<p style=\"margin: 8px 0 4px 0; font-size: 13px; font-weight: 600; color: #334155;\">Scores (1–5):</p>")
        parts.append("<ul style=\"margin: 0 0 8px 0; padding-left: 20px; font-size: 13px; color: #475569;\">")
        for key, val in scores.items():
            if val is not None:
                parts.append(f"<li>{_score_label(key)}: {val}</li>")
        parts.append("</ul>")

    if comments:
        parts.append(f"<p style=\"margin: 8px 0 0 0; font-size: 13px; color: #475569;\"><strong>Notes / comments:</strong> {comments}</p>")

    parts.append("</div>")
    return "".join(parts)


async def _get_previous_rounds_and_transcript(job_id: str, applicant_email: str, base_static_dir: Path) -> tuple:
    """
    Fetch previous rounds and AI transcript for a candidate+job.
    Returns: (previous_rounds_section_html, is_first_round, transcript_s3_url_or_none)
    Transcript is stored in S3 only; no local file.
    """
    try:
        applied = await job_applied_collection.find_one(
            {"job_id": job_id, "email": applicant_email}
        )
        previous_rounds = (applied or {}).get("previous_rounds") or []

        if not previous_rounds:
            return (
                "<p><strong>Previous rounds:</strong> This is the first round.</p>",
                True,
                None,
            )

        lines = ["<p style=\"margin: 0 0 12px 0; font-size: 14px; font-weight: 600; color: #334155;\">Details of previous rounds:</p>"]
        ai_transcript_sections: List[Tuple[str, list]] = []

        for idx, pr in enumerate(previous_rounds, 1):
            rtype = pr.get("type", "")
            feedback_id = pr.get("feedback_id")
            round_name = pr.get("round", "Round")
            fb = None

            if rtype == "ai_interview" and feedback_id:
                fb = await interview_feedback_collection.find_one({"feedback_id": feedback_id})
                if fb and fb.get("transcript"):
                    ai_transcript_sections.append((round_name, fb["transcript"]))

            lines.append(_format_one_previous_round(pr, idx))

            # Include AI interview LLM evaluation (score + suggestion) for interviewer emails
            if rtype == "ai_interview" and fb and fb.get("llm_evaluation"):
                ev = fb["llm_evaluation"]
                score = ev.get("score", "—")
                suggestion = html_module.escape((ev.get("suggestion") or "")[:2000])
                lines.append(
                    "<div style=\"margin: -8px 0 16px 16px; padding: 10px; background: #f0fdf4; "
                    "border-radius: 8px; border-left: 3px solid #22c55e;\">"
                    "<p style=\"margin: 0 0 6px 0; font-size: 13px; font-weight: 600; color: #166534;\">"
                    "Panel evaluation</p>"
                    f"<p style=\"margin: 0 0 4px 0; font-size: 13px; color: #334155;\"><strong>Score:</strong> {score}/100</p>"
                    f"<p style=\"margin: 0; font-size: 13px; color: #475569;\">{suggestion}</p>"
                    "</div>"
                )
            if rtype == "ai_interview" and fb:
                lines.append(_ai_interview_media_block(fb))

        transcript_url = _upload_combined_ai_transcripts_to_s3(
            ai_transcript_sections, applicant_email, job_id
        ) if ai_transcript_sections else None

        return ("".join(lines), False, transcript_url)

    except Exception as e:
        print(f"⚠️ Error fetching previous rounds/transcript: {e}")
        return (
            "<p><strong>Previous rounds:</strong> This is the first round.</p>",
            True,
            None,
        )



def _media_token(feedback_id: str, kind: str) -> str:
    """Signature for a lifetime AI-interview media link (cannot be guessed or changed to another interview)."""
    import hmac, hashlib
    key = (os.getenv("JWT_SECRET_KEY") or os.getenv("JWT_ACCESS_SECRET") or "prism-media").encode()
    return hmac.new(key, f"{feedback_id}:{kind}".encode(), hashlib.sha256).hexdigest()[:40]


def _media_link(feedback_id: str, kind: str) -> str:
    base = (os.getenv("BACKEND_PUBLIC_URL") or os.getenv("BACKEND_URL") or "").strip().rstrip("/")
    return f"{base}/api/media/ai-interview/{feedback_id}/{kind}?t={_media_token(feedback_id, kind)}"


def _ai_interview_media_block(fb: dict) -> str:
    """Email lines for an AI interview round: transcript + face & eye check video. The links never expire:
    each click goes through PRISM, which opens the file with a fresh short-lived S3 link."""
    from services.email_layout import link
    fid = fb.get("feedback_id")
    if not fid:
        return ""
    style = "margin: -4px 0 6px 16px; font-size: 14px; color: #334155;"
    out = ['<div data-prism-ai-media="1" style="margin: 0 0 16px 0;">']
    if fb.get("transcript"):
        out.append(f'<p style="{style}"><strong>An AI interview was conducted.</strong> '
                   f'{link(_media_link(fid, "transcript"), "View transcript")}</p>')
    fm = fb.get("face_eye_metrics") or {}
    if fm.get("annotated_video_url") and not fm.get("error"):
        out.append(f'<p style="{style}"><strong>AI interview video:</strong> '
                   f'{link(_media_link(fid, "video"), "View AI interview video")} '
                   '<span style="color: #64748b; font-size: 12px;">(opens in a new tab)</span></p>')
    out.append("</div>")
    return "".join(out) if len(out) > 2 else ""


@app.get("/api/media/ai-interview/{feedback_id}/{kind}")
async def open_ai_interview_media(feedback_id: str, kind: str, t: str = ""):
    """Lifetime link from emails: checks the signature, then shows the transcript or opens the video."""
    import hmac
    from fastapi.responses import RedirectResponse, HTMLResponse
    if kind not in ("video", "transcript") or not hmac.compare_digest(t or "", _media_token(feedback_id, kind)):
        raise HTTPException(status_code=404, detail="This link is not valid.")
    fb = await interview_feedback_collection.find_one({"feedback_id": feedback_id, "type": "ai_interview"})
    if not fb:
        raise HTTPException(status_code=404, detail="Interview not found.")
    if kind == "video":
        fm = fb.get("face_eye_metrics") or {}
        url = fm.get("annotated_video_url")
        if not url:
            raise HTTPException(status_code=404, detail="The interview video is not available.")
        signed = generate_presigned_url(url, expires_in=3600) or url
        return RedirectResponse(signed, status_code=302)
    job = await _find_job_any_state(fb.get("job_id")) or {}
    rows = []
    for m in fb.get("transcript") or []:
        who = "AI interviewer" if m.get("role") == "assistant" else (fb.get("applicant_name") or "Candidate")
        rows.append(f"<div class='m {'ai' if m.get('role') == 'assistant' else 'c'}'><b>{html_module.escape(who)}</b>"
                    f"<p>{html_module.escape(m.get('text') or '')}</p></div>")
    title = f"AI interview transcript - {fb.get('applicant_name') or ''}"
    meta = " | ".join(x for x in [job.get("role") or "", fb.get("round") or "",
                                  str(fb.get("started_at") or "")[:16]] if x)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html_module.escape(title)}</title><style>
body{{font-family:Arial,Helvetica,sans-serif;background:#f6f6f3;color:#15171a;margin:0;padding:24px}}
.w{{max-width:760px;margin:0 auto;background:#fff;border:1px solid #e3e3de;border-radius:12px;padding:24px}}
h1{{font-size:20px;margin:0 0 4px}} .meta{{color:#5f6670;font-size:13px;margin:0 0 20px}}
.m{{border-radius:10px;padding:10px 14px;margin:0 0 10px;max-width:85%}} .m p{{margin:4px 0 0;line-height:1.55}}
.ai{{background:#f0f0ec}} .c{{background:#e7f5f3;margin-left:auto}} b{{font-size:12px;color:#5f6670}}
</style></head><body><div class="w"><h1>{html_module.escape(title)}</h1><p class="meta">{html_module.escape(meta)}</p>
{''.join(rows) or '<p>No transcript was saved for this interview.</p>'}</div></body></html>"""
    return HTMLResponse(page)


def _read_text_from_static_file(static_dir: Path, relative_or_static_path: str) -> str:
    """
    Read a file from static dir and extract text. Supports PDF, DOCX, TXT.
    Path can be e.g. /static/files/jds/x.pdf, static/files/jds/x.pdf, or files/jds/x.pdf.
    Returns '' on failure.
    """
    if not relative_or_static_path or not isinstance(relative_or_static_path, str):
        return ""
    p = relative_or_static_path.strip()
    if p.startswith("/static/"):
        p = p[8:].lstrip("/")
    elif p.startswith("static/"):
        p = p[7:].lstrip("/")
    else:
        p = p.lstrip("/")
    # Ignore full URLs (e.g. https://...)
    if p.startswith("http://") or p.startswith("https://"):
        return ""
    if not p:
        return ""
    full = static_dir / p
    if not full.exists():
        return ""
    try:
        content = full.read_bytes()
        # Try RAG extractor if available (supports PDF, DOCX, etc.)
        try:
            from services.rag import extract_text_from_file
            out = extract_text_from_file(content, full.name)
            if out and not out.startswith("Error:"):
                return out.strip()
        except ImportError:
            pass
        # Fallback: PDF via PyPDF2 or raw decode
        if full.suffix.lower() == ".pdf":
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
            return "\n".join((page.extract_text() or "") for page in pdf_reader.pages).strip()
        return content.decode("utf-8", errors="ignore").strip() or ""
    except Exception as e:
        print(f"⚠️ Could not extract text from {full}: {e}")
        return ""


def _read_text_from_static_file_or_s3(static_dir: Path, path_or_url: str) -> str:
    """
    Read file and extract text from S3 URL only (no local storage).
    Supports PDF, DOCX, TXT. Returns '' if not S3 URL or on failure.
    """
    if not path_or_url or not isinstance(path_or_url, str):
        return ""
    path_or_url = path_or_url.strip()
    if not is_s3_url(path_or_url):
        return ""
    try:
        content = download_from_s3_url(path_or_url)
        if not content:
            return ""
        name = path_or_url.split("/")[-1].split("?")[0] or "file.pdf"
        try:
            from services.rag import extract_text_from_file
            out = extract_text_from_file(content, name)
            if out and not out.startswith("Error:"):
                return out.strip()
        except ImportError:
            pass
        if name.lower().endswith(".pdf"):
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
            return "\n".join((page.extract_text() or "") for page in pdf_reader.pages).strip()
        return content.decode("utf-8", errors="ignore").strip() or ""
    except Exception as e:
        print(f"⚠️ Could not extract text from S3 URL: {e}")
        return ""


def _local_path_or_download_s3(static_dir: Path, path_or_url: str) -> Optional[str]:
    """
    Return a local temp file path for reading/attachment only when path_or_url is an S3 URL.
    Downloads from S3 to a temp file (caller should delete after use).
    Non-S3 paths are not supported (storage is S3-only); returns None.
    """
    if not path_or_url or not isinstance(path_or_url, str):
        return None
    path_or_url = path_or_url.strip()
    if not is_s3_url(path_or_url):
        return None
    try:
        content = download_from_s3_url(path_or_url)
        if not content:
            return None
        import tempfile
        ext = "." + path_or_url.split("/")[-1].split("?")[0].split(".")[-1] if "." in path_or_url.split("/")[-1] else ".bin"
        if len(ext) > 5:
            ext = ".bin"
        fd, path = tempfile.mkstemp(suffix=ext)
        os.close(fd)
        with open(path, "wb") as f:
            f.write(content)
        return path
    except Exception as e:
        print(f"⚠️ S3 download for attachment failed: {e}")
        return None


def _build_employees_data_from_org(static_dir: Path, org_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build list of parsed-resume dicts from org employees_details for ComparatorAgent.
    Uses parsed_resume_data when present; otherwise fetches resume from URL (S3 or local) and parses.
    """
    if not org_data:
        return []
    employees_details = org_data.get("employees_details", [])
    if not employees_details:
        return []
    result = []
    for emp in employees_details:
        parsed = emp.get("parsed_resume_data") or emp.get("parsedResumeData")
        if isinstance(parsed, dict) and (parsed.get("Name") is not None or parsed.get("Education") is not None):
            result.append(parsed)
            continue
        # Not parsed when the employee was added: skip it here instead of paying for an AI parse
        # on EVERY application (the result was never saved, so it repeated forever).
        print(f"[APPLY] employee without parsed resume skipped for comparison: {emp.get('name') or emp.get('email') or '?'}")
    return result


# Strict hiring panel prompt for AI interview evaluation (JD + transcript -> structured evaluation)
AI_INTERVIEW_EVAL_SYSTEM_PROMPT = """You are a strict, fair senior hiring panel evaluating a candidate's AI voice-interview transcript against a Job Description (JD).

EVIDENCE RULES
- Judge ONLY what the candidate actually said in the transcript. Lines starting with "Interviewer:" are the
  AI interviewer's questions; never credit the candidate for content the interviewer said.
- Do not use outside assumptions about the candidate (no resume, no guessing). If a JD requirement was not
  discussed or the candidate did not demonstrate it, it is NOT demonstrated.
- Transcripts come from speech-to-text: ignore filler words, small transcription errors and grammar;
  judge substance, accuracy and clarity of reasoning.
- Penalize vague answers, buzzwords without explanation, incorrect statements, missing fundamentals,
  evasive or very short answers. Reward correct, specific, well-reasoned answers with real examples.

SUB-SCORES (integers 0-100). Bands: 85-100 exceptional and clearly hire-ready; 70-84 solid with minor gaps;
50-69 borderline, lacks depth or consistency; 30-49 weak; 0-29 no meaningful evidence.
- technical_depth: correctness and depth of the candidate's technical/domain answers.
- jd_alignment: how many of the JD's key requirements the candidate demonstrated in the interview.
- problem_solving: structured reasoning, trade-offs, handling of follow-up or scenario questions.
- communication: clarity, structure and confidence of answers (not accent or grammar).

OUTPUT FIELDS
- jd_requirements_covered / jd_requirements_not_demonstrated: short phrases from the JD.
- strengths: 0-5 specific points, each referring to what the candidate said.
- concerns: 0-6 specific weaknesses, wrong answers, or missing JD areas.
- evidence_sufficient: false if the candidate answered too little (e.g. ended early, one-line answers,
  mostly silent) to judge fit reliably.
- summary: 2-3 sentences for the hiring manager: overall verdict, key strength, key gap.
Use empty lists where nothing applies."""


async def _evaluate_ai_interview_with_llm(jd_text: str, transcript: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Evaluate an AI interview transcript against the JD with OpenAI structured outputs.

    Returns the ``llm_evaluation`` dict stored on interview feedback, or None if there is no
    transcript/JD, no OPENAI_API_KEY, or the model call fails. Keys:
      score (int 0-100), suggestion (str, multi-line; shown in UI), recommendation
      (strong_yes|yes|maybe|no), sub_scores {technical_depth, jd_alignment, problem_solving,
      communication}, strengths, concerns, jd_requirements_covered,
      jd_requirements_not_demonstrated (list[str]), evidence_sufficient (bool), summary (str),
      candidate_turns (int), model (str), evaluated_at (ISO str).
    """
    from services.output_formatter import (
        INTERVIEW_EVAL_SCHEMA,
        AgentError,
        acall_openai_json,
        format_interview_transcript,
        normalize_interview_evaluation,
        resolve_model,
    )

    if not transcript or not (jd_text or "").strip():
        return None
    formatted = format_interview_transcript(transcript)
    if not formatted["text"].strip():
        return None
    model = resolve_model("OPENAI_AI_INTERVIEW_EVAL_MODEL")
    meta = {
        "candidate_turns": formatted["candidate_turns"],
        "model": model,
        "evaluated_at": datetime.utcnow().isoformat() + "Z",
    }
    if formatted["candidate_words"] == 0:
        # Candidate never answered: no LLM call needed, the result is deterministic.
        result = normalize_interview_evaluation(
            {"evidence_sufficient": False, "summary": "The candidate did not answer any interview questions."},
            candidate_words=0,
        )
        return {**result, **meta}
    if not os.getenv("OPENAI_API_KEY"):
        print("[WARN] OPENAI_API_KEY not set, skipping AI interview LLM evaluation")
        return None
    user_content = (
        f"Job Description:\n<<<\n{jd_text.strip()[:15000]}\n>>>\n\n"
        f"Interview Transcript:\n<<<\n{formatted['text']}\n>>>"
    )
    try:
        raw = await acall_openai_json(
            system_prompt=AI_INTERVIEW_EVAL_SYSTEM_PROMPT,
            user_prompt=user_content,
            schema_name="ai_interview_evaluation",
            schema=INTERVIEW_EVAL_SCHEMA,
            model=model,
            max_tokens=1500,
            temperature=0.0,
        )
        result = normalize_interview_evaluation(raw, candidate_words=formatted["candidate_words"])
        return {**result, **meta}
    except AgentError as e:
        print(f"[WARN] AI interview LLM evaluation failed: {e}")
        return None
    except Exception as e:
        print(f"[WARN] AI interview LLM evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return None


app.mount("/static", StaticFiles(directory=static_dir), name="static")

async def _fill_candidate_statuses(jobs: list) -> None:
    """
    Attach the latest status/applied_at to every job.applied_candidates entry using ONE query
    (previously one query per candidate), and drop heavy fields not needed by job lists.
    """
    job_ids = [j.get("job_id") for j in jobs if j.get("applied_candidates")]
    if not job_ids:
        return
    status_map = {}
    cursor = job_applied_collection.find(
        {"job_id": {"$in": job_ids}},
        {"_id": 0, "job_id": 1, "email": 1, "status": 1, "applied_at": 1},
    )
    async for rec in cursor:
        status_map[(rec.get("job_id"), rec.get("email"))] = rec
    for job in jobs:
        for candidate in job.get("applied_candidates") or []:
            candidate.pop("additional_details", None)  # large AI text; loaded in the applicants view instead
            rec = status_map.get((job.get("job_id"), candidate.get("email")))
            if rec:
                candidate["status"] = rec.get("status", "applied")
                candidate["applied_at"] = rec.get("applied_at")
            else:
                candidate["status"] = "applied"


async def _ensure_indexes() -> None:
    """Create the indexes the hot queries need (idempotent)."""
    specs = [
        (job_applied_collection, [("job_id", 1), ("email", 1)]),
        (job_applied_collection, [("email", 1)]),
        (open_jobs_collection, [("job_id", 1)]),
        (ongoing_jobs_collection, [("job_id", 1)]),
        (closed_jobs_collection, [("job_id", 1)]),
        (open_jobs_collection, [("company.email", 1), ("created_at", -1)]),
        (ongoing_jobs_collection, [("company.email", 1), ("created_at", -1)]),
        (closed_jobs_collection, [("company.email", 1), ("closed_at", -1)]),
        (open_jobs_collection, [("application_close_date", 1)]),
        (users_collection, [("email", 1)]),
        (organization_members_collection, [("member_email", 1), ("status", 1)]),
        (user_data_collection, [("user_email", 1)]),
        (interview_webhook_collection, [("webhook_id", 1)]),
        (interview_webhook_collection, [("job_id", 1), ("applicantEmail", 1), ("created_at", -1)]),
        (offer_webhook_collection, [("job_id", 1), ("applicantEmail", 1), ("created_at", -1)]),
        (interview_feedback_collection, [("feedback_id", 1)]),
        (job_applied_collection, [("track_token", 1)]),
        (db["bulk_imports"], [("batch_id", 1)]),
        (interview_feedback_collection, [("job_id", 1), ("applicant_email", 1)]),
    ]
    for coll, keys in specs:
        try:
            await coll.create_index(keys)
        except Exception as e:
            print(f"index create skipped for {coll.name} {keys}: {e}")


async def _job_status_scheduler() -> None:
    """Move expired open jobs to ongoing every few minutes (instead of on every page load)."""
    while True:
        try:
            moved = await move_expired_jobs_to_ongoing()
            if moved:
                print(f"job scheduler: moved {moved} expired job(s) to ongoing")
        except Exception as e:
            print(f"job scheduler error: {e}")
        await asyncio.sleep(int(os.getenv("JOB_STATUS_INTERVAL_SECONDS", "300")))


async def _recording_retention_scheduler() -> None:
    """
    Privacy: delete AI-interview video recordings older than RECORDING_RETENTION_DAYS.
    Transcript and scores are kept. Disabled when the env var is unset or 0.
    """
    while True:
        try:
            days = int(os.getenv("RECORDING_RETENTION_DAYS", "0") or 0)
            if days > 0:
                cutoff = datetime.utcnow() + timedelta(hours=5, minutes=30) - timedelta(days=days)  # completed_at is IST
                cursor = interview_feedback_collection.find({
                    "type": "ai_interview",
                    "completed_at": {"$lt": cutoff},
                    "recordings_deleted_at": {"$exists": False},
                })
                deleted = 0
                async for fb in cursor:
                    for key in ("recording_path", "camera_recording_path"):
                        url = fb.get(key) or ""
                        if url and is_s3_url(url):
                            await asyncio.to_thread(delete_from_s3_url, url)
                    await interview_feedback_collection.update_one(
                        {"_id": fb["_id"]},
                        {"$set": {"recording_path": "", "camera_recording_path": "",
                                  "recordings_deleted_at": datetime.utcnow()}},
                    )
                    deleted += 1
                if deleted:
                    print(f"retention: deleted recordings of {deleted} AI interview(s) older than {days} days")
        except Exception as e:
            print(f"retention scheduler error: {e}")
        await asyncio.sleep(6 * 3600)


@app.on_event("startup")
async def _startup_tasks():
    await _ensure_indexes()
    asyncio.create_task(_job_status_scheduler())
    asyncio.create_task(_recording_retention_scheduler())
    asyncio.create_task(_recording_sweeper())

if local_storage():
    LOCAL_S3_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/local-s3", StaticFiles(directory=LOCAL_S3_DIR), name="local-s3")

# Security
security = HTTPBearer()


# ==================== MODELS ====================

class DemoRequest(BaseModel):
    name: str
    email: EmailStr
    phone: str
    companyName: str
    position: str
    date: str
    time: str
    comments: Optional[str] = ""

class BuyCreditsRequest(BaseModel):
    num_credits: int  # Number of credits to buy (1 credit = $10)
    payment_method: Literal["paypal", "razorpay"] = Field(
        default="paypal",
        validation_alias=AliasChoices("payment_method", "paymentMethod"),
    )

class CaptureOrderRequest(BaseModel):
    order_id: str
    org_email: str
    payment_id: Optional[str] = None  # Razorpay payment_id for verify
    signature: Optional[str] = None   # Razorpay signature for verify


# ==================== HELPER FUNCTIONS ====================

async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify JWT token and get current user with org member info"""
    token = credentials.credentials
    payload = verify_token(token, "access")
    
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token"
        )
    
    email = payload.get("sub")
    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload"
        )
    
    user = await users_collection.find_one({"email": email})
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    # Check if this is an org member
    member_info = await organization_members_collection.find_one({
        "member_email": email,
        "status": "accepted"
    })
    
    # Enhance user dict with member info
    if member_info:
        user["org_email"] = member_info["org_email"]
        user["role"] = member_info["role"]
        user["is_org_member"] = True
    else:
        # This is the owner/main account
        user["org_email"] = email  # Owner's email is the org email
        user["role"] = "owner"
        user["is_org_member"] = False
    
    return user


# ==================== PERMISSION HELPER FUNCTIONS ====================

def is_org_owner(current_user: dict) -> bool:
    """Check if user is organization owner"""
    return current_user.get("role") == "owner" and not current_user.get("is_org_member", False)

def is_org_member(current_user: dict) -> bool:
    """Check if user is organization member"""
    return current_user.get("is_org_member", False)

def get_org_email(current_user: dict) -> str:
    """Get organization email (owner's email)"""
    return current_user.get("org_email") or current_user.get("email")

def can_edit_job(job: dict, current_user: dict) -> bool:
    """Check if user can edit a specific job"""
    # Owner can edit all jobs in their org
    if is_org_owner(current_user):
        return job.get("company", {}).get("email") == get_org_email(current_user)
    
    # Member can only edit jobs they created
    if is_org_member(current_user):
        return job.get("created_by") == current_user.get("email")
    
    return False


# ==================== AUTHENTICATION ENDPOINTS ====================

@app.post("/api/auth/signup", status_code=status.HTTP_200_OK)
async def signup(user_data: UserSignup, background_tasks: BackgroundTasks):
    """
    User/Organization Signup - Send OTP to email
    
    IMPORTANT: This endpoint ONLY sends OTP. Account creation happens ONLY
    after successful OTP verification in /api/auth/verify-otp endpoint.
    """
    try:
        # Check if user already exists with ANY user_type (one email = one account)
        existing_user = await users_collection.find_one({
            "email": user_data.email
        })
        
        if existing_user:
            existing_type = existing_user.get("user_type", "user")
            print(f"❌ [SIGNUP] Duplicate email detected: {user_data.email} already registered as {existing_type}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Email already registered as {existing_type}. Each email can only have one account type."
            )
        
        print(f"✅ [SIGNUP] Email {user_data.email} is available for {user_data.user_type} signup")
        
        # Generate and store OTP (NO account creation here)
        otp = generate_otp()
        await store_otp(db, user_data.email, otp)
        
        # Send OTP email in background (non-blocking)
        from services.email_service import send_otp_email
        background_tasks.add_task(send_otp_email, user_data.email, otp, "signup")
        
        return {
            "success": True,
            "message": "OTP sent to email. Please verify to complete signup."
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Signup error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/auth/verify-otp", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def verify_otp_and_create_user(data: dict = Body(...)):
    """
    Verify OTP and create user account
    
    SECURITY: Account is ONLY created AFTER successful OTP verification.
    If OTP verification fails, no account is created.
    """
    try:
        # Extract fields from request body
        email = data.get("email")
        password = data.get("password")
        name = data.get("name")
        user_type = data.get("user_type", "user")
        otp = data.get("otp")
        
        # Validate required fields
        if not all([email, password, name, otp]):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing required fields: email, password, name, and otp are required"
            )
        
        # ===== CRITICAL: Verify OTP FIRST - account creation ONLY happens after successful verification =====
        otp_result = await verify_otp(db, email, otp)
        
        # If OTP verification fails, immediately return error - NO account creation
        if not otp_result.get("success", False):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=otp_result.get("message", "OTP verification failed. Account cannot be created.")
            )
        
        # Additional safety check: Ensure OTP verification was definitely successful
        if otp_result.get("success") is not True:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="OTP verification failed. Account cannot be created."
            )
        
        # ===== Only proceed with account creation if OTP verification was successful =====
        
        # Check if user already exists with ANY user_type (one email = one account)
        existing_user = await users_collection.find_one({
            "email": email
        })
        
        if existing_user:
            existing_type = existing_user.get("user_type", "user")
            print(f"❌ [VERIFY-OTP] Duplicate email detected: {email} already registered as {existing_type}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Email already registered as {existing_type}. Each email can only have one account type."
            )
        
        print(f"✅ [VERIFY-OTP] Email {email} is available, proceeding with {user_type} account creation")
        
        # Only after successful OTP verification, proceed with account creation
        # Hash password
        hashed_password = get_password_hash(password)
        
        # Create user document
        user_doc = {
            "email": email,
            "password": hashed_password,
            "name": name,
            "user_type": user_type,
            "is_verified": True,
            # Job-post credits (existing system)
            "credits": 1,
            # Separate AI interview credits (1 free AI interview for new orgs)
            "ai_interview_credits": 1 if user_type == "organization" else 0,
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow()
        }
        
        result = await users_collection.insert_one(user_doc)
        user_id = str(result.inserted_id)
        
        # If organization, create organization data document
        if user_type == "organization":
            org_data = {
                "name": name,
                "email": email,
                "logo_path": "",
                "category": "",
                "company_size": "",
                "website": "",
                "number": "",
                "founded": "",
                "location": "",
                "about_company": "",
                "linkedin_link": "",
                "instagram_link": "",
                "external_webhook_url": "",
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow()
            }
            await organization_data_collection.insert_one(org_data)
        elif user_type == "user":
            # Create user data document for standard user
            user_profile_data = {
                "name": name,
                "user_email": email, # Matching the schema used in user_profile endpoints
                "gender": "",
                "dob": "",
                "location": "",
                "phone": "",
                "summary": "",
                "education": [],
                "skills": [],
                "languages": [],
                "experience": [],
                "certifications": [],
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow()
            }
            await user_data_collection.insert_one(user_profile_data)
        
        # Generate tokens
        token_data = {"sub": email, "user_type": user_type}
        access_token = create_access_token(token_data)
        refresh_token = create_refresh_token(token_data)
        
        # Store refresh token
        await refresh_tokens_collection.insert_one({
            "user_id": user_id,
            "token": refresh_token,
            "created_at": datetime.utcnow()
        })
        
        return TokenResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            user={
                "id": user_id,
                "email": email,
                "name": name,
                "user_type": user_type
            }
        )
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Verify OTP error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/auth/login", response_model=TokenResponse)
async def login(login_data: UserLogin):
    """
    User/Organization Login
    """
    try:
        # Find user
        user = await users_collection.find_one({
            "email": login_data.email,
            "user_type": login_data.user_type
        })
        
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password"
            )
        
        # Verify password
        if not verify_password(login_data.password, user["password"]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password"
            )
        
        # Check if this is an org member
        member_info = await organization_members_collection.find_one({
            "member_email": login_data.email,
            "status": "accepted"
        })
        
        # Generate tokens with member info
        if member_info:
            token_data = {
                "sub": login_data.email,
                "user_type": login_data.user_type,
                "org_email": member_info["org_email"],
                "role": member_info["role"],
                "is_org_member": True
            }
        else:
            token_data = {
                "sub": login_data.email,
                "user_type": login_data.user_type
            }
        
        access_token = create_access_token(token_data)
        refresh_token = create_refresh_token(token_data)
        
        # Store refresh token
        await refresh_tokens_collection.insert_one({
            "user_id": str(user["_id"]),
            "token": refresh_token,
            "created_at": datetime.utcnow()
        })
        
        # Prepare user response
        user_response = {
            "id": str(user["_id"]),
            "email": user["email"],
            "name": user["name"],
            "user_type": user["user_type"]
        }
        
        # Add member info if applicable
        if member_info:
            user_response["org_email"] = member_info["org_email"]
            user_response["role"] = member_info["role"]
            user_response["is_org_member"] = True
        
        return TokenResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            user=user_response
        )
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Login error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/auth/refresh-token")
async def refresh_access_token(token_request: RefreshTokenRequest):
    """
    Refresh access token using refresh token
    """
    try:
        # Verify refresh token
        payload = verify_token(token_request.refresh_token, "refresh")
        
        if not payload:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired refresh token"
            )
        
        # Check if refresh token exists in database
        token_doc = await refresh_tokens_collection.find_one({
            "token": token_request.refresh_token
        })
        
        if not token_doc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Refresh token not found"
            )
        
        # Generate new access token with all original payload data
        # Preserve org_email, role, and is_org_member for members
        token_data = {
            "sub": payload.get("sub"),
            "user_type": payload.get("user_type")
        }
        
        # Preserve member info if present in original token
        if payload.get("org_email"):
            token_data["org_email"] = payload.get("org_email")
        if payload.get("role"):
            token_data["role"] = payload.get("role")
        if payload.get("is_org_member"):
            token_data["is_org_member"] = payload.get("is_org_member")
        
        access_token = create_access_token(token_data)
        
        return {
            "success": True,
            "access_token": access_token,
            "token_type": "bearer"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Refresh token error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/auth/logout")
async def logout(token_request: RefreshTokenRequest):
    """
    Logout - Delete refresh token
    """
    try:
        result = await refresh_tokens_collection.delete_one({
            "token": token_request.refresh_token
        })
        
        return {
            "success": True,
            "message": "Logged out successfully"
        }
    
    except Exception as e:
        print(f"❌ Logout error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/auth/forgot-password")
async def forgot_password(email_data: dict = Body(...)):
    """
    Send OTP for password reset
    """
    try:
        email = email_data.get("email")
        user_type = email_data.get("user_type", "user")
        
        # One email = one account (signup enforces it), so find the account by email alone:
        # the person may have the wrong tab (Candidate/Organization) selected when they ask.
        email = (email or "").strip()
        user = await users_collection.find_one({"email": email}) if email else None
        
        if not user:
            # Don't reveal if user exists
            return {
                "success": True,
                "message": "If the email exists, an OTP has been sent"
            }
        
        # Generate and store OTP
        otp = generate_otp()
        await store_otp(db, email, otp)
        
        # Send OTP email
        from services.email_service import send_otp_email
        await send_otp_email(email, otp, "reset")
        
        return {
            "success": True,
            "message": "OTP sent to email"
        }
    
    except Exception as e:
        print(f"❌ Forgot password error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/auth/reset-password")
async def reset_password(reset_data: PasswordReset):
    """
    Reset password with OTP
    """
    try:
        # Verify OTP
        otp_result = await verify_otp(db, reset_data.email, reset_data.otp)
        
        if not otp_result["success"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=otp_result["message"]
            )
        
        # Hash new password
        hashed_password = get_password_hash(reset_data.new_password)
        
        # Update password
        result = await users_collection.update_one(
            {"email": reset_data.email},
            {"$set": {
                "password": hashed_password,
                "updated_at": datetime.utcnow()
            }}
        )
        
        if result.modified_count == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )

        # Sign out every old session: whoever knew the old password must not stay logged in.
        _u = await users_collection.find_one({"email": reset_data.email}, {"_id": 1})
        if _u:
            await refresh_tokens_collection.delete_many({"user_id": str(_u["_id"])})

        return {
            "success": True,
            "message": "Password reset successful"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Reset password error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ==================== FILE UPLOAD ENDPOINT ====================

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...), current_user: dict = Depends(get_current_user)):
    """
    Upload a file to S3 only. Returns the S3 URL. Requires login; max 15 MB.
    """
    try:
        file_ext = os.path.splitext(file.filename)[1] or ""
        content = await file.read()
        if len(content) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File is too large (max 15 MB)")
        content_type = file.content_type or None
        try:
            file_url = upload_bytes_to_s3(
                content,
                key_prefix="uploads",
                file_extension=file_ext,
                content_type=content_type,
            )
        except ValueError as e:
            print(f"❌ S3 not configured: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="File storage (S3) is not configured. Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, S3_BUCKET_NAME and AWS_REGION in .env."
            )
        return {
            "success": True,
            "url": file_url,
            "filename": file.filename
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Upload error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Upload failed: {str(e)}"
        )


# ==================== RESUME PARSER ENDPOINT ====================

@app.post("/api/parse-resume")
async def parse_resume(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user)
):
    """
    Parse resume PDF and return structured data (Protected)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )
        
        # Read file content
        file_content = await file.read()
        
        if not file_content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty file provided"
            )
        
        # Extract text from PDF
        parser = ResumeParser()
        try:
            resume_text = parser.extract_text_from_pdf(file_content)
            if not resume_text or len(resume_text.strip()) < 10:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Could not extract text from PDF. Please ensure the PDF contains readable text."
                )
        except ValueError as e:
            print(f"❌ Error extracting text from PDF: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to extract text from PDF: {str(e)}"
            )
        
        # Parse resume
        try:
            parsed_data = await asyncio.to_thread(parser.parse, resume_text)
        except Exception as parse_error:
            print(f"❌ Error parsing resume text: {parse_error}")
            print(f"Resume text length: {len(resume_text)}")
            # Return a basic structure if parsing fails completely
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to parse resume content. Please try again or check the resume format. Error: {str(parse_error)}"
            )
        
        return {
            "success": True,
            "parsed_data": parsed_data
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Unexpected error parsing resume: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error parsing resume: {str(e)}"
        )


# ==================== USER PROFILE ENDPOINTS ====================

@app.post("/api/user-profile")
async def create_user_profile(
    profile_data: Dict[str, Any] = Body(...),
    current_user: dict = Depends(get_current_user)
):
    """
    Save candidate profile data to MongoDB (Protected)
    """
    try:
        print(f"🔍 [POST /api/user-profile] Request from: {current_user.get('email')}")
        
        # Remove _id if it exists to prevent duplicate key errors during upsert
        if "_id" in profile_data:
            profile_data.pop("_id")

        # Add user email and name to profile
        profile_data["user_email"] = current_user["email"]
        profile_data["name"] = current_user["name"]
        profile_data["updated_at"] = datetime.utcnow()
        
        # Update existing document or create if not exists
        result = await user_data_collection.update_one(
            {"user_email": current_user["email"]},
            {"$set": profile_data},
            upsert=True
        )
        
        print(f"✅ [POST /api/user-profile] Update result: {result.modified_count} modified, {result.upserted_id} upserted")
        
        return {
            "success": True,
            "message": "Profile saved successfully"
        }
    except Exception as e:
        print(f"❌ Error saving profile: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error saving profile: {str(e)}"
        )


@app.get("/api/user-profile")
async def get_user_profile(current_user: dict = Depends(get_current_user)):
    """
    Get user's profile data (Protected)
    """
    try:
        profile = await user_data_collection.find_one({
            "user_email": current_user["email"]
        })
        
        if not profile:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Profile not found"
            )
        
        # Convert ObjectId to string
        profile["_id"] = str(profile["_id"])
        
        return {
            "success": True,
            "profile": profile
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching profile: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ==================== ORGANIZATION PROFILE ENDPOINTS ====================

@app.post("/api/organization-profile")
async def create_organization_profile(
    profile_data: Dict[str, Any] = Body(...),
    current_user: dict = Depends(get_current_user)
):
    """
    Save/Update organization profile data to MongoDB (Protected)
    """
    try:
        print(f"🔍 [POST /api/organization-profile] Request from: {current_user.get('email')}")
        print(f"🔍 [POST /api/organization-profile] Data: {profile_data}")

        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            print(f"❌ [POST /api/organization-profile] User is not organization: {current_user.get('user_type')}")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )
        
        # Check if user is owner (members cannot edit profile)
        if not is_org_owner(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organization owners can edit the profile. Members can view but not modify."
            )
        
        # Get org email (for consistency, use get_org_email)
        org_email = get_org_email(current_user)
        
        # Remove _id if it exists
        if "_id" in profile_data:
            profile_data.pop("_id")

        # Update organization data by email
        profile_data["email"] = org_email
        profile_data["updated_at"] = datetime.utcnow()
        
        # Ensure employees_details is an array if provided
        if "employees_details" in profile_data and not isinstance(profile_data["employees_details"], list):
            profile_data["employees_details"] = []
        
        # Update existing document or create if not exists
        result = await organization_data_collection.update_one(
            {"email": org_email},
            {"$set": profile_data},
            upsert=True
        )
        print(f"✅ [POST /api/organization-profile] Update result: {result.modified_count} modified, {result.upserted_id} upserted")
        
        return {
            "success": True,
            "message": "Organization profile saved successfully"
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error saving organization profile: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error saving organization profile: {str(e)}"
        )


@app.get("/api/organization-profile")
async def get_organization_profile(current_user: dict = Depends(get_current_user)):
    """
    Get organization's profile data (Protected)
    Members see the organization's profile (not their own)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )
        
        # Get org email (for members, this is their org_email, for owners it's their email)
        org_email = get_org_email(current_user)
        
        profile = await organization_data_collection.find_one({
            "email": org_email
        })
        
        if not profile:
            # Return empty profile structure if not found
            return {
                "success": True,
                "profile": {
                    "name": current_user.get("name", ""),
                    "email": current_user["email"],
                    "logo_path": "",
                    "category": "",
                    "company_size": "",
                    "website": "",
                    "number": "",
                    "founded": "",
                    "location": "",
                    "about_company": "",
                    "linkedin_link": "",
                    "instagram_link": "",
                    "external_webhook_url": ""
                }
            }
        
        # Convert ObjectId to string
        profile["_id"] = str(profile["_id"])
        
        return {
            "success": True,
            "profile": profile
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching organization profile: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ==================== LINKEDIN (ORG-ONLY) ENDPOINTS ====================

def _generate_oauth_state() -> str:
    """Generate a random state for OAuth."""
    return str(uuid.uuid4()).replace("-", "")[:32]


def _generate_pkce_pair() -> tuple:
    """
    Generate a PKCE code_verifier and code_challenge (S256 method).
    Returns (code_verifier, code_challenge).
    """
    import secrets as _secrets
    import hashlib as _hashlib
    code_verifier = _secrets.token_urlsafe(43)          # 43-128 chars, URL-safe
    digest = _hashlib.sha256(code_verifier.encode()).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return code_verifier, code_challenge


@app.get("/api/oauth/linkedin/connect")
async def linkedin_connect(
    current_user: dict = Depends(get_current_user),
):
    """
    Start LinkedIn OAuth (org owner only). Stores profile_id = org_email.
    Returns authorization_url for frontend redirect.
    """
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can access this endpoint")
    if not is_org_owner(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organization owners can connect LinkedIn")
    if not LINKEDIN_CLIENT_ID or not LINKEDIN_CLIENT_SECRET:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="LinkedIn OAuth not configured. Set LINKEDIN_CLIENT_ID and LINKEDIN_CLIENT_SECRET.",
        )
    profile_id = get_org_email(current_user)
    state = _generate_oauth_state()
    oauth_sessions[state] = {
        "profile_id": profile_id,
        "timestamp": datetime.utcnow().isoformat(),
        "platform": "linkedin",
    }
    auth_params = {
        "response_type": "code",
        "client_id": LINKEDIN_CLIENT_ID,
        "redirect_uri": LINKEDIN_REDIRECT_URI,
        "scope": "openid profile email w_member_social",
        "state": state,
    }
    auth_url = f"{LINKEDIN_AUTH_URL}?{urlencode(auth_params)}"
    return {"success": True, "authorization_url": auth_url}


@app.get("/api/oauth/linkedin/callback")
async def linkedin_callback(code: str, state: str):
    """
    LinkedIn OAuth callback. Exchanges code for token and saves credential by profile_id (org email).
    No auth required (called by LinkedIn redirect).
    """
    if state not in oauth_sessions:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or expired state. Please try connecting again.")
    session_data = oauth_sessions.pop(state)
    profile_id = session_data.get("profile_id")
    if not profile_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid session.")

    if not LINKEDIN_CLIENT_ID or not LINKEDIN_CLIENT_SECRET:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="LinkedIn OAuth not configured.")

    token_data = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": LINKEDIN_REDIRECT_URI,
        "client_id": LINKEDIN_CLIENT_ID,
        "client_secret": LINKEDIN_CLIENT_SECRET,
    }
    token_response = requests.post(
        LINKEDIN_TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data=token_data,
        timeout=10,
    )
    if token_response.status_code != 200:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"LinkedIn token exchange failed: {token_response.text}",
        )
    token_json = token_response.json()
    access_token = token_json.get("access_token")
    if not access_token:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No access token in LinkedIn response.")

    userinfo_response = requests.get(
        LINKEDIN_USERINFO_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=10,
    )
    user_data = userinfo_response.json() if userinfo_response.status_code == 200 else {}
    expires_in = token_json.get("expires_in", 5184000)

    save_social_credential(profile_id, "linkedin", {
        "access_token": access_token,
        "refresh_token": token_json.get("refresh_token"),
        "expires_in": expires_in,
        "platform_user_id": user_data.get("sub"),
        "platform_username": user_data.get("name", "LinkedIn User"),
        "platform_email": user_data.get("email"),
    })

    frontend_base = get_frontend_base_url()
    redirect_url = f"{frontend_base}/organization-profile?linkedin_connected=1"
    return RedirectResponse(url=redirect_url)


@app.get("/api/oauth/linkedin/status")
async def linkedin_status(current_user: dict = Depends(get_current_user)):
    """
    Return whether the organization's LinkedIn is connected (org only).
    Uses org_email (owner's email) as profile_id.
    """
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can access this endpoint")
    profile_id = get_org_email(current_user)
    cred = get_social_credential(profile_id, "linkedin")
    connected = cred is not None and not is_token_expired(cred)
    return {"connected": connected}


@app.post("/api/organization-jobpost/{job_id}/post-linkedin")
async def post_job_to_linkedin(
    job_id: str,
    current_user: dict = Depends(get_current_user),
):
    """
    Post an existing job to LinkedIn using the org owner's connected account (org only).
    """
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can access this endpoint")

    org_email = get_org_email(current_user)
    access_token = get_active_access_token(org_email, "linkedin")
    if not access_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Connect LinkedIn first in your organization profile, then try again.",
        )

    # Find job in open or ongoing (same org)
    job = await open_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
    if not job:
        job = await ongoing_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    company_name = job.get("company", {}).get("name", "")
    role = job.get("role", "")
    location = job.get("location", "")
    job_type = job.get("job_type", "full_time")
    openings = job.get("number_of_openings", 1)
    app_close = job.get("application_close_date", "")
    notes = (job.get("notes") or "")[:500]
    file_path = (job.get("file_path") or "").strip()

    frontend_base = get_frontend_base_url()
    job_url = f"{frontend_base}/jobs/{job_id}" if job_id else frontend_base

    # Commentary text (same with or without document attach)
    text_parts = [
        "We're hiring!",
        "",
        f"Role: {role}",
        f"Company: {company_name}",
        f"Location: {location}",
        *([f"Work mode: {work_mode_label(job)}"] if work_mode_label(job) else []),
        f"Type: {job_type.replace('_', ' ').title()}",
        f"Openings: {openings}",
    ]
    if app_close:
        text_parts.append(f"Apply by: {app_close}")
    if notes:
        text_parts.append("")
        text_parts.append(notes)
    text_parts.append("")
    text_parts.append(f"Apply here: {job_url}")
    commentary = "\n".join(text_parts)

    # Prefer posting with JD attached as document (LinkedIn Documents API)
    result = None
    if file_path:
        local_jd_path = _local_path_or_download_s3(static_dir, file_path)  # S3 only: downloads to temp for LinkedIn API
        if local_jd_path:
            doc_title = f"JD_{role.replace(' ', '_')[:30]}.pdf" if role else "Job_Description.pdf"
            try:
                result = post_to_linkedin_with_document(
                    access_token=access_token,
                    local_file_path=local_jd_path,
                    commentary=commentary,
                    document_title=doc_title,
                )
                if not result.get("success"):
                    print(f"[LinkedIn] Document post failed (will fallback to text+link): {result.get('error', '')}")
            finally:
                tmp_prefix = tempfile.gettempdir() or "/tmp"
                if local_jd_path and is_s3_url(file_path) and str(local_jd_path).startswith(tmp_prefix):
                    try:
                        os.unlink(local_jd_path)
                    except Exception:
                        pass

    # Fallback: post with text and JD as link (try ARTICLE link card first, then text-only)
    if not result or not result.get("success"):
        jd_url_for_post = None
        if file_path:
            jd_url_for_post = to_object_url(file_path) if is_s3_url(file_path) else (os.getenv("BACKEND_URL") or "http://localhost:5555").rstrip("/") + (file_path if file_path.startswith("/") else f"/{file_path}")
            commentary_with_jd = commentary.replace("Apply here:", f"📎 Job description (PDF): {jd_url_for_post}\n\nApply here:")
        else:
            commentary_with_jd = commentary
        result = post_to_linkedin(access_token=access_token, text=commentary_with_jd, article_url=jd_url_for_post)
        if not result.get("success") and jd_url_for_post:
            result = post_to_linkedin(access_token=access_token, text=commentary_with_jd)

    if not result.get("success"):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=result.get("error", "Failed to post to LinkedIn"),
        )
    return {"success": True, "message": "Job posted to LinkedIn", "post_id": result.get("post_id")}


# ==================== SALESFORCE (ORG-ONLY) ENDPOINTS ====================

@app.get("/api/oauth/salesforce/connect")
async def salesforce_connect(current_user: dict = Depends(get_current_user)):
    """
    Start Salesforce OAuth flow (org owner only).
    Returns authorization_url for the frontend to redirect to.
    """
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can connect Salesforce")
    if not is_org_owner(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organization owners can connect Salesforce")
    if not SF_CLIENT_ID or not SF_CLIENT_SECRET:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Salesforce OAuth not configured. Set SF_CLIENT_ID and SF_CLIENT_SECRET.",
        )

    profile_id = get_org_email(current_user)
    state = _generate_oauth_state()
    code_verifier, code_challenge = _generate_pkce_pair()
    oauth_sessions[state] = {
        "profile_id": profile_id,
        "timestamp": datetime.utcnow().isoformat(),
        "platform": "salesforce",
        "code_verifier": code_verifier,
    }
    params = {
        "response_type": "code",
        "client_id": SF_CLIENT_ID,
        "redirect_uri": SF_REDIRECT_URI,
        "scope": "api refresh_token",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    auth_url = f"{SALESFORCE_AUTH_URL}?{urlencode(params)}"
    return {"success": True, "authorization_url": auth_url}


@app.get("/api/oauth/salesforce/callback")
async def salesforce_callback(code: str, state: str):
    """
    Salesforce OAuth callback. Exchanges authorization code for tokens.
    No auth required — called by Salesforce redirect.
    """
    if state not in oauth_sessions:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or expired state. Please try connecting again.")
    session_data = oauth_sessions.pop(state)
    profile_id = session_data.get("profile_id")
    if not profile_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid session.")

    if not SF_CLIENT_ID or not SF_CLIENT_SECRET:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Salesforce OAuth not configured.")

    token_body: Dict[str, Any] = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": SF_REDIRECT_URI,
        "client_id": SF_CLIENT_ID,
        "client_secret": SF_CLIENT_SECRET,
    }
    # Include PKCE code_verifier if it was used during the authorization request
    if session_data.get("code_verifier"):
        token_body["code_verifier"] = session_data["code_verifier"]

    token_resp = requests.post(
        SALESFORCE_TOKEN_URL,
        data=token_body,
        timeout=15,
    )
    if token_resp.status_code != 200:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Salesforce token exchange failed: {token_resp.text}",
        )

    token_data = token_resp.json()
    if not token_data.get("access_token"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No access token in Salesforce response.")

    save_salesforce_credential(profile_id, token_data)

    frontend_base = get_frontend_base_url()
    return RedirectResponse(url=f"{frontend_base}/organization-profile?salesforce_connected=1")


@app.get("/api/oauth/salesforce/status")
async def salesforce_status(current_user: dict = Depends(get_current_user)):
    """Return whether the organization's Salesforce is connected (org only)."""
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can access this endpoint")
    profile_id = get_org_email(current_user)
    cred = get_salesforce_credential(profile_id)
    connected = cred is not None and bool(cred.get("access_token"))
    return {"connected": connected}


async def _build_job_integration_payload(job_id: str, job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build the canonical job payload used for external integrations
    (Salesforce, JSON download, and external webhooks).
    """
    applied_candidates_payload: list[Dict[str, Any]] = []
    for candidate in job.get("applied_candidates") or []:
        candidate_email = candidate.get("email")

        # Full application record from job-applied collection
        applied_record = await job_applied_collection.find_one({
            "job_id": job_id,
            "email": candidate_email,
        })

        # Full user profile from user_data collection
        user_profile = await user_data_collection.find_one({"email": candidate_email})

        # Build profile info block
        profile_info: Dict[str, Any] = {}
        if user_profile:
            user_profile.pop("_id", None)
            parsed = user_profile.get("parsed_resume_data") or {}
            profile_info = {
                "phone": user_profile.get("phone") or parsed.get("Number"),
                "location": user_profile.get("location") or parsed.get("Location"),
                "gender": user_profile.get("gender"),
                "date_of_birth": user_profile.get("date_of_birth"),
                "education": parsed.get("Education", []),
                "experience": parsed.get("Experience", []),
                "projects": parsed.get("Projects", []),
                "skills": parsed.get("Skills", []),
                "certifications": parsed.get("Certifications", []),
                "languages": parsed.get("Languages", []),
                "achievements": parsed.get("Achievements", []),
            }

        # Split additional_details into form data and AI evaluation text.
        # The combined string is stored as: "<form data>\n\n--- AI Evaluation ---\n<eval text>"
        raw_additional = candidate.get("additional_details") or ""
        ai_eval_separator = "--- AI Evaluation ---"
        if ai_eval_separator in raw_additional:
            parts = raw_additional.split(ai_eval_separator, 1)
            clean_additional = parts[0].strip()
            extracted_ai_eval = parts[1].strip() if len(parts) > 1 else None
        else:
            clean_additional = raw_additional.strip()
            extracted_ai_eval = None

        candidate_status = (applied_record.get("status") if applied_record else None) or candidate.get("status")

        candidate_entry: Dict[str, Any] = {
            "name": candidate.get("name"),
            "email": candidate_email,
            "resume_url": candidate.get("resume_url"),
            "additional_details": clean_additional,
            "profile_info": profile_info,
            # ai_evaluation: prefer dedicated DB field; fall back to text parsed from additional_details
            "ai_evaluation": extracted_ai_eval,
        }

        if applied_record:
            applied_record.pop("_id", None)
            db_ai_eval = applied_record.get("ai_evaluation")
            if db_ai_eval:
                candidate_entry["ai_evaluation"] = db_ai_eval
            candidate_entry["previous_rounds"] = applied_record.get("previous_rounds", [])
            candidate_entry["ongoing_rounds"] = applied_record.get("ongoing_rounds", [])
            candidate_entry["applied_at"] = str(applied_record.get("applied_at", ""))

        # status goes last for readability in the Salesforce record
        candidate_entry["status"] = candidate_status

        applied_candidates_payload.append(candidate_entry)

    # Build job payload
    min_pkg = job.get("job_package_lpa_min") or job.get("min_package") or 0
    max_pkg = job.get("job_package_lpa_max") or job.get("max_package") or 0
    if min_pkg or max_pkg:
        package_str = f"{min_pkg}-{max_pkg} LPA" if min_pkg != max_pkg else f"{max_pkg} LPA"
    else:
        _pkg = job.get("job_package_lpa") or job.get("package")
        package_str = f"{_pkg} LPA" if _pkg not in (None, "") else ""

    job_payload: Dict[str, Any] = {
        "role": job.get("role"),
        "posted_by": job.get("company", {}).get("name"),
        "location": job.get("location"),
        "jd_link": job.get("file_path"),
        "when_posted": str(job.get("created_at", "")),
        "no_of_openings": job.get("number_of_openings"),
        "job_package": package_str,
        "job_type": job.get("job_type"),
        "apply_by": str(job.get("application_close_date", "")),
        "notes": job.get("notes"),
        "work_mode": job.get("work_mode"),
        "office_days": job.get("office_days"),
        "applied_candidates": applied_candidates_payload,
    }

    return job_payload


@app.post("/api/organization-jobpost/{job_id}/push-salesforce")
async def push_job_to_salesforce(
    job_id: str,
    dry_run: bool = False,
    current_user: dict = Depends(get_current_user),
):
    """
    Push a job's full data (including all candidate details) to Salesforce
    as a PRISM_Jobs__c record. Creates the custom object/field if absent.
    Only org members can call; owner must have connected Salesforce.
    """
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can push to Salesforce")

    org_email = get_org_email(current_user)
    cred = get_salesforce_credential(org_email)
    if not cred or not cred.get("access_token"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Salesforce not connected. Please connect Salesforce in your Organization Profile first.",
        )

    # Search across all job collections (closed first, then ongoing, then open)
    job = await closed_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
    job_collection_name = "closed-jobs"
    if not job:
        job = await ongoing_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
        job_collection_name = "ongoing-jobs"
    if not job:
        job = await open_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
        job_collection_name = "open-jobs"
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    # If already pushed, we will UPDATE the existing Salesforce record with fresh data
    # (handles the case where first push created an empty record due to propagation lag,
    # and also keeps Salesforce records up-to-date when re-pushed)
    existing_record_id = job.get("salesforce_record_id") if job.get("salesforce_pushed") else None

    # Gather full candidate data and build canonical payload
    job_payload = await _build_job_integration_payload(job_id, job)

    record_name = f"{job.get('role', 'Unknown Role')} ({job_id})"

    # Allow frontend to download the exact payload without pushing to Salesforce
    if dry_run:
        return {
            "success": True,
            "already_pushed": bool(existing_record_id),
            "job_payload": job_payload,
        }

    access_token = cred["access_token"]
    instance_url = cred.get("instance_url", "")

    def _has_entity_deleted_error(res: Dict[str, Any]) -> bool:
        """Check if Salesforce returned ENTITY_IS_DELETED error."""
        err = (res.get("error") or "") if isinstance(res, dict) else ""
        return "ENTITY_IS_DELETED" in err.upper()

    # First attempt: use existing_record_id when present to avoid duplicates
    if existing_record_id:
        result = ensure_prism_object_and_update(access_token, instance_url, job_payload, existing_record_id)
        # If the record was deleted in Salesforce, fall back to creating a fresh one
        if not result["success"] and _has_entity_deleted_error(result):
            existing_record_id = None
            result = ensure_prism_object_and_push(access_token, instance_url, job_payload, record_name)
    else:
        result = ensure_prism_object_and_push(access_token, instance_url, job_payload, record_name)

    # Retry once with refreshed token on authentication failure
    if not result["success"] and SF_CLIENT_ID and SF_CLIENT_SECRET:
        new_token = refresh_salesforce_token(org_email, SF_CLIENT_ID, SF_CLIENT_SECRET)
        if new_token:
            if existing_record_id:
                result = ensure_prism_object_and_update(new_token, instance_url, job_payload, existing_record_id)
                # Again, if the record was deleted in Salesforce, create a new one
                if not result["success"] and _has_entity_deleted_error(result):
                    existing_record_id = None
                    result = ensure_prism_object_and_push(new_token, instance_url, job_payload, record_name)
            else:
                result = ensure_prism_object_and_push(new_token, instance_url, job_payload, record_name)

    if not result["success"]:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=result.get("error", "Failed to push to Salesforce"),
        )

    # Mark job as pushed in MongoDB
    target_collection = {
        "closed-jobs": closed_jobs_collection,
        "ongoing-jobs": ongoing_jobs_collection,
        "open-jobs": open_jobs_collection,
    }[job_collection_name]

    await target_collection.update_one(
        {"job_id": job_id},
        {
            "$set": {
                "salesforce_pushed": True,
                "salesforce_record_id": result.get("record_id"),
                "salesforce_pushed_at": datetime.utcnow().isoformat() + "Z",
            }
        },
    )

    action = "updated" if existing_record_id else "pushed"
    return {
        "success": True,
        "message": f"Job data {action} in Salesforce successfully",
        "record_id": result.get("record_id"),
        "already_pushed": bool(existing_record_id),
    }


@app.post("/api/organization-jobpost/{job_id}/trigger-webhook")
async def trigger_job_webhook(
    job_id: str,
    current_user: dict = Depends(get_current_user),
):
    """
    Trigger external webhook with the same job payload used for Salesforce/JSON download.
    Sends POST <external_webhook_url> with JSON body.
    """
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can trigger webhooks")

    org_email = get_org_email(current_user)
    org_data = await organization_data_collection.find_one({"email": org_email})
    webhook_url = (org_data or {}).get("external_webhook_url") if org_data else None
    if not webhook_url or not isinstance(webhook_url, str) or not webhook_url.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Webhook not configured. Please add a Webhook URL in your Organization Profile.",
        )

    webhook_url = webhook_url.strip()

    # Search across all job collections (closed first, then ongoing, then open)
    job = await closed_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
    if not job:
        job = await ongoing_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
    if not job:
        job = await open_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    job_payload = await _build_job_integration_payload(job_id, job)

    # Ensure payload is fully JSON-serializable (convert datetimes, etc. to strings)
    try:
        safe_payload = json.loads(json.dumps(job_payload, default=str))
    except Exception as e:
        print(f"❌ Failed to serialize webhook payload for job {job_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to serialize job data for webhook.",
        )

    try:
        resp = requests.post(webhook_url, json=safe_payload, timeout=10)
    except Exception as e:
        print(f"❌ Error calling external webhook for job {job_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Error calling external webhook. Please verify the URL and try again.",
        )

    if not (200 <= resp.status_code < 300):
        print(f"❌ Webhook call failed for job {job_id}: status={resp.status_code}, body={resp.text[:500]}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Webhook endpoint returned HTTP {resp.status_code}.",
        )

    return {
        "success": True,
        "message": "Webhook triggered successfully",
        "status_code": resp.status_code,
    }


# ==================== ORGANIZATION MEMBERS ENDPOINTS ====================

class InviteMemberRequest(BaseModel):
    name: str
    email: EmailStr

class BulkInviteMemberRequest(BaseModel):
    members: list[InviteMemberRequest]

@app.post("/api/organization/invite-member")
async def invite_member(
    request: InviteMemberRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """
    Invite a new member to the organization (Owner only)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )
        
        # Check if user is owner
        if not is_org_owner(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organization owners can invite members"
            )
        
        org_email = current_user["email"]
        
        print(f"🔍 [INVITE-MEMBER] Owner: {org_email}, Inviting: {request.email}")
        
        # Check if member already exists
        existing_member = await organization_members_collection.find_one({
            "org_email": org_email,
            "member_email": request.email
        })
        
        if existing_member:
            member_status = existing_member.get("status", "unknown")
            print(f"❌ [INVITE-MEMBER] Member already exists with status: {member_status}")
            if member_status == "accepted":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="This email is already a member of your organization"
                )
            elif member_status == "pending":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="An invitation has already been sent to this email"
                )
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Member exists with status: {member_status}"
                )
        
        # Check if email already has ANY account (user or organization)
        existing_user = await users_collection.find_one({
            "email": request.email
        })
        
        if existing_user:
            existing_type = existing_user.get("user_type", "user")
            print(f"❌ [INVITE-MEMBER] Email already registered as: {existing_type}")
            if existing_user.get("email") == org_email:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Cannot invite yourself"
                )
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"This email is already registered as {existing_type}. Cannot invite an email that already has an account."
                )
        
        print(f"✅ [INVITE-MEMBER] Email {request.email} is available for invitation")
        
        # Generate unique invite token
        invite_token = str(uuid.uuid4())
        
        # Get organization name
        org_data = await organization_data_collection.find_one({"email": org_email})
        org_name = org_data.get("name", org_email) if org_data else org_email
        
        # Create member record
        member_doc = {
            "org_email": org_email,
            "member_email": request.email,
            "member_name": request.name,
            "role": "member",
            "status": "pending",
            "invite_token": invite_token,
            "invited_by": org_email,
            "invited_at": datetime.utcnow(),
            "accepted_at": None,
            "password_hash": None,
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow()
        }
        
        await organization_members_collection.insert_one(member_doc)
        
        # Send invitation email in background (non-blocking)
        from services.email_service import send_member_invitation_email
        frontend_url = get_frontend_base_url()
        invite_link = f"{frontend_url}/invite-accept/{invite_token}"
        
        background_tasks.add_task(
            send_member_invitation_email,
            request.email,
            request.name,
            org_name,
            invite_link
        )
        
        print(f"✅ [POST /api/organization/invite-member] Invitation created for {request.email}")
        
        return {
            "success": True,
            "message": "Invitation sent successfully"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error inviting member: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error inviting member: {str(e)}"
        )


@app.post("/api/organization/invite-members-bulk")
async def invite_members_bulk(
    request: BulkInviteMemberRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """
    Invite multiple members to the organization at once (Owner only)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )
        
        # Check if user is owner
        if not is_org_owner(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organization owners can invite members"
            )
        
        org_email = current_user["email"]
        
        # Get organization name
        org_data = await organization_data_collection.find_one({"email": org_email})
        org_name = org_data.get("name", org_email) if org_data else org_email
        frontend_url = get_frontend_base_url()
        
        results = {
            "success": [],
            "failed": []
        }
        
        for member_data in request.members:
            try:
                # Check if member already exists
                existing_member = await organization_members_collection.find_one({
                    "org_email": org_email,
                    "member_email": member_data.email
                })
                
                if existing_member:
                    if existing_member.get("status") == "accepted":
                        results["failed"].append({
                            "email": member_data.email,
                            "reason": "Already a member"
                        })
                        continue
                    elif existing_member.get("status") == "pending":
                        results["failed"].append({
                            "email": member_data.email,
                            "reason": "Invitation already sent"
                        })
                        continue
                
                # Check if email already has ANY account
                existing_user = await users_collection.find_one({
                    "email": member_data.email
                })
                
                if existing_user:
                    if existing_user.get("email") == org_email:
                        results["failed"].append({
                            "email": member_data.email,
                            "reason": "Cannot invite yourself"
                        })
                        continue
                    else:
                        existing_type = existing_user.get("user_type", "user")
                        results["failed"].append({
                            "email": member_data.email,
                            "reason": f"Already registered as {existing_type}"
                        })
                        continue
                
                # Generate unique invite token
                invite_token = str(uuid.uuid4())
                
                # Create member record
                member_doc = {
                    "org_email": org_email,
                    "member_email": member_data.email,
                    "member_name": member_data.name,
                    "role": "member",
                    "status": "pending",
                    "invite_token": invite_token,
                    "invited_by": org_email,
                    "invited_at": datetime.utcnow(),
                    "accepted_at": None,
                    "password_hash": None,
                    "created_at": datetime.utcnow(),
                    "updated_at": datetime.utcnow()
                }
                
                await organization_members_collection.insert_one(member_doc)
                
                # Send invitation email in background
                invite_link = f"{frontend_url}/invite-accept/{invite_token}"
                from services.email_service import send_member_invitation_email
                background_tasks.add_task(
                    send_member_invitation_email,
                    member_data.email,
                    member_data.name,
                    org_name,
                    invite_link
                )
                
                results["success"].append({
                    "email": member_data.email,
                    "name": member_data.name
                })
                
            except Exception as e:
                print(f"❌ Error inviting {member_data.email}: {e}")
                results["failed"].append({
                    "email": member_data.email,
                    "reason": str(e)
                })
        
        print(f"✅ [POST /api/organization/invite-members-bulk] Invited {len(results['success'])} members, {len(results['failed'])} failed")
        
        return {
            "success": True,
            "message": f"Invited {len(results['success'])} member(s), {len(results['failed'])} failed",
            "results": results
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error in bulk invite: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error inviting members: {str(e)}"
        )


class RespondInviteRequest(BaseModel):
    token: str
    action: str  # "accept" or "reject"
    password: Optional[str] = None

@app.post("/api/organization/respond-invite")
async def respond_invite(request: RespondInviteRequest):
    """
    Accept or reject organization invitation (Public endpoint)
    """
    try:
        if request.action not in ["accept", "reject"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Action must be 'accept' or 'reject'"
            )
        
        # Find member record by token
        member_info = await organization_members_collection.find_one({
            "invite_token": request.token,
            "status": "pending"
        })
        
        if not member_info:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Invalid or expired invitation token"
            )
        
        if request.action == "reject":
            # Update status to rejected
            await organization_members_collection.update_one(
                {"invite_token": request.token},
                {
                    "$set": {
                        "status": "rejected",
                        "updated_at": datetime.utcnow()
                    }
                }
            )
            
            return {
                "success": True,
                "message": "Invitation rejected"
            }
        
        # Accept action
        if not request.password:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Password is required to accept invitation"
            )
        
        if len(request.password) < 8:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Password must be at least 8 characters long"
            )
        
        member_email = member_info["member_email"]
        member_name = member_info["member_name"]
        org_email = member_info["org_email"]
        
        # Check if user already exists with ANY user_type
        existing_user = await users_collection.find_one({"email": member_email})
        
        if existing_user:
            # Check if existing user is already a member of this org
            existing_member = await organization_members_collection.find_one({
                "member_email": member_email,
                "org_email": org_email,
                "status": "accepted"
            })
            
            if existing_member:
                # Already a member, just update status
                await organization_members_collection.update_one(
                    {"invite_token": request.token},
                    {
                        "$set": {
                            "status": "accepted",
                            "accepted_at": datetime.utcnow(),
                            "updated_at": datetime.utcnow()
                        }
                    }
                )
            else:
                # User exists but not as member - check if they're organization type
                if existing_user.get("user_type") != "organization":
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="This email is already registered as a candidate. Cannot add as organization member."
                    )
                # User exists as organization type, just update member record
                await organization_members_collection.update_one(
                    {"invite_token": request.token},
                    {
                        "$set": {
                            "status": "accepted",
                            "accepted_at": datetime.utcnow(),
                            "updated_at": datetime.utcnow()
                        }
                    }
                )
        else:
            # Create new user account as organization member
            password_hash = get_password_hash(request.password)
            
            user_doc = {
                "email": member_email,
                "name": member_name,
                "password": password_hash,
                "user_type": "organization",
                "org_member_of": org_email,
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow()
            }
            
            await users_collection.insert_one(user_doc)
            
            # Update member record
            await organization_members_collection.update_one(
                {"invite_token": request.token},
                {
                    "$set": {
                        "status": "accepted",
                        "password_hash": password_hash,
                        "accepted_at": datetime.utcnow(),
                        "updated_at": datetime.utcnow()
                    }
                }
            )
        
        print(f"✅ [POST /api/organization/respond-invite] Member {member_email} accepted invitation")
        
        return {
            "success": True,
            "message": "Invitation accepted successfully. You can now login.",
            "email": member_email
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error responding to invite: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error responding to invite: {str(e)}"
        )


@app.get("/api/organization/members")
async def get_organization_members(current_user: dict = Depends(get_current_user)):
    """
    Get all members of the organization (Owner only)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )
        
        # Check if user is owner
        if not is_org_owner(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organization owners can view members"
            )
        
        org_email = current_user["email"]
        
        # Get all members
        members_cursor = organization_members_collection.find({
            "org_email": org_email
        }).sort("created_at", -1)
        
        members = []
        async for member in members_cursor:
            member["_id"] = str(member["_id"])
            # Don't send password hash
            if "password_hash" in member:
                del member["password_hash"]
            members.append(member)
        
        return {
            "success": True,
            "members": members
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching members: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error fetching members: {str(e)}"
        )


class ResendInviteRequest(BaseModel):
    member_email: EmailStr

@app.post("/api/organization/resend-invite")
async def resend_invitation(
    request: ResendInviteRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """
    Resend invitation email to a pending member (Owner only)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )
        
        # Check if user is owner
        if not is_org_owner(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organization owners can resend invitations"
            )
        
        org_email = current_user["email"]
        
        # Find the member
        member_info = await organization_members_collection.find_one({
            "org_email": org_email,
            "member_email": request.member_email
        })
        
        if not member_info:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Member not found"
            )
        
        if member_info.get("status") == "accepted":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Member has already accepted the invitation"
            )
        
        # Generate new invite token
        invite_token = str(uuid.uuid4())
        
        # Update member record with new token
        await organization_members_collection.update_one(
            {"org_email": org_email, "member_email": request.member_email},
            {
                "$set": {
                    "invite_token": invite_token,
                    "invited_at": datetime.utcnow(),
                    "updated_at": datetime.utcnow()
                }
            }
        )
        
        # Get organization name
        org_data = await organization_data_collection.find_one({"email": org_email})
        org_name = org_data.get("name", org_email) if org_data else org_email
        
        # Send invitation email in background
        from services.email_service import send_member_invitation_email
        frontend_url = get_frontend_base_url()
        invite_link = f"{frontend_url}/invite-accept/{invite_token}"
        
        background_tasks.add_task(
            send_member_invitation_email,
            request.member_email,
            member_info["member_name"],
            org_name,
            invite_link
        )
        
        print(f"✅ [POST /api/organization/resend-invite] Resent invitation to {request.member_email}")
        
        return {
            "success": True,
            "message": "Invitation resent successfully"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error resending invitation: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error resending invitation: {str(e)}"
        )


# ==================== PAYMENT ENDPOINTS ====================

@app.get("/api/payments/config")
async def get_payments_config():
    """Return public payment config (credit prices in USD) from env for UI display."""
    credit_price_usd = float(os.getenv("CREDIT_PRICE_USD", "1.0"))
    ai_interview_credit_price_usd = float(os.getenv("AI_INTERVIEW_CREDIT_PRICE_USD", "1.0"))
    return {
        "credit_price_usd": credit_price_usd,
        "ai_interview_credit_price_usd": ai_interview_credit_price_usd,
    }


@app.post("/api/payments/buy-credits")
async def buy_credits(
    request: BuyCreditsRequest,
    current_user: dict = Depends(get_current_user)
):
    """Create payment order for buying credits (Org owner only). Supports PayPal and Razorpay."""
    print(f"[BUY_CREDITS] >>> Request hit this backend (localhost:5555 if you see this in local terminal)")
    try:
        # Only org owners can buy credits
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can buy credits"
            )
        
        if not is_org_owner(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organization owners can purchase credits"
            )
        
        if request.num_credits < 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Number of credits must be at least 1"
            )
        
        # Calculate amount using env-based credit price (default 1 USD per credit)
        credit_price_usd = float(os.getenv("CREDIT_PRICE_USD", "1.0"))
        amount_usd = request.num_credits * credit_price_usd
        org_email = get_org_email(current_user)
        frontend_url = get_frontend_base_url()
        payment_method = getattr(request, "payment_method", None) or "paypal"
        print(f"[BUY_CREDITS] payment_method={payment_method!r} num_credits={request.num_credits}")

        credit_type = "job_post"

        if payment_method == "razorpay":
            # Razorpay: amount in INR (paise). USD to INR rate from env.
            usd_to_inr = float(os.getenv("USD_TO_INR_RATE", "91.93"))
            amount_inr = amount_usd * usd_to_inr
            amount_paise = int(round(amount_inr * 100))
            receipt_id = f"credits_{uuid.uuid4().hex[:12]}"
            razorpay_order = create_razorpay_order(
                amount_paise=amount_paise,
                currency="INR",
                receipt=receipt_id,
                notes={"num_credits": request.num_credits, "org_email": org_email},
            )
            order_id_razor = razorpay_order["id"]
            payment_doc = {
                "order_id": order_id_razor,
                "payment_provider": "razorpay",
                "razorpay_order_id": order_id_razor,
                "org_email": org_email,
                "amount": amount_inr,
                "amount_paise": amount_paise,
                "currency": "INR",
                "num_credits": request.num_credits,
                "credit_type": credit_type,
                "status": "created",
                "description": f"Purchase {request.num_credits} credit(s)",
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow(),
            }
            await payments_collection.insert_one(payment_doc)
            razorpay_key_id = os.getenv("RAZORPAY_KEY_ID")
            if not razorpay_key_id:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Razorpay is not configured (RAZORPAY_KEY_ID missing)"
                )
            return {
                "success": True,
                "payment_method": "razorpay",
                "order_id": order_id_razor,
                "razorpay_order_id": order_id_razor,
                "razorpay_key_id": razorpay_key_id,
                "amount_paise": amount_paise,
                "currency": "INR",
                "amount": amount_inr,
                "num_credits": request.num_credits,
                "credit_type": credit_type,
            }
        else:
            # PayPal
            result = await create_payment_order(
                amount=amount_usd,
                currency="USD",
                description=f"Purchase {request.num_credits} credit(s) for job postings",
                return_url=f"{frontend_url}/payment/success",
                cancel_url=f"{frontend_url}/payment/cancel"
            )
            payment_doc = {
                "order_id": result["order_id"],
                "payment_provider": "paypal",
                "paypal_order_id": result["paypal_order_id"],
                "org_email": org_email,
                "amount": amount_usd,
                "currency": "USD",
                "num_credits": request.num_credits,
                "status": "created",
                "description": f"Purchase {request.num_credits} credit(s)",
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow()
            }
            await payments_collection.insert_one(payment_doc)
            return {
                "success": True,
                "payment_method": "paypal",
                "order_id": result["order_id"],
                "approval_url": result["approval_url"],
                "amount": amount_usd,
                "num_credits": request.num_credits
            }
    
    except HTTPException:
        raise
    except ValueError as e:
        if "RAZORPAY" in str(e):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Razorpay is not configured"
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
    except Exception as e:
        err_msg = str(e)
        print(f"❌ Error creating credit purchase order: {e}")
        # Surface Razorpay/API errors so frontend can show them (e.g. invalid key)
        if "razorpay" in err_msg.lower() or "invalid" in err_msg.lower() or "unauthorized" in err_msg.lower():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=err_msg
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating payment order: {err_msg}"
        )


@app.post("/api/payments/buy-ai-credits")
async def buy_ai_credits(
    request: BuyCreditsRequest,
    current_user: dict = Depends(get_current_user),
):
    """
    Create payment order for buying AI interview credits (Org owner only).
    Uses separate AI_INTERVIEW_CREDIT_PRICE_USD from env.
    """
    print(f"[BUY_AI_CREDITS] >>> Request hit this backend")
    try:
        # Only org owners can buy credits
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can buy AI interview credits",
            )

        if not is_org_owner(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organization owners can purchase AI interview credits",
            )

        if request.num_credits < 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Number of credits must be at least 1",
            )

        # Calculate amount using env-based AI interview credit price
        ai_credit_price_usd = float(os.getenv("AI_INTERVIEW_CREDIT_PRICE_USD", "1.0"))
        amount_usd = request.num_credits * ai_credit_price_usd
        org_email = get_org_email(current_user)
        frontend_url = get_frontend_base_url()
        payment_method = getattr(request, "payment_method", None) or "paypal"
        print(
            f"[BUY_AI_CREDITS] payment_method={payment_method!r} num_credits={request.num_credits}"
        )

        credit_type = "ai_interview"

        if payment_method == "razorpay":
            # Razorpay: amount in INR (paise). USD to INR rate from env.
            usd_to_inr = float(os.getenv("USD_TO_INR_RATE", "91.93"))
            amount_inr = amount_usd * usd_to_inr
            amount_paise = int(round(amount_inr * 100))
            receipt_id = f"ai_credits_{uuid.uuid4().hex[:12]}"
            razorpay_order = create_razorpay_order(
                amount_paise=amount_paise,
                currency="INR",
                receipt=receipt_id,
                notes={
                    "num_credits": request.num_credits,
                    "org_email": org_email,
                    "credit_type": credit_type,
                },
            )
            order_id_razor = razorpay_order["id"]
            payment_doc = {
                "order_id": order_id_razor,
                "payment_provider": "razorpay",
                "razorpay_order_id": order_id_razor,
                "org_email": org_email,
                "amount": amount_inr,
                "amount_paise": amount_paise,
                "currency": "INR",
                "num_credits": request.num_credits,
                "credit_type": credit_type,
                "status": "created",
                "description": f"Purchase {request.num_credits} AI interview credit(s)",
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow(),
            }
            await payments_collection.insert_one(payment_doc)
            razorpay_key_id = os.getenv("RAZORPAY_KEY_ID")
            if not razorpay_key_id:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Razorpay is not configured (RAZORPAY_KEY_ID missing)",
                )
            return {
                "success": True,
                "payment_method": "razorpay",
                "order_id": order_id_razor,
                "razorpay_order_id": order_id_razor,
                "razorpay_key_id": razorpay_key_id,
                "amount_paise": amount_paise,
                "currency": "INR",
                "amount": amount_inr,
                "num_credits": request.num_credits,
            }
        else:
            # PayPal
            result = await create_payment_order(
                amount=amount_usd,
                currency="USD",
                description=f"Purchase {request.num_credits} AI interview credit(s)",
                return_url=f"{frontend_url}/payment/success",
                cancel_url=f"{frontend_url}/payment/cancel",
            )
            payment_doc = {
                "order_id": result["order_id"],
                "payment_provider": "paypal",
                "paypal_order_id": result["paypal_order_id"],
                "org_email": org_email,
                "amount": amount_usd,
                "currency": "USD",
                "num_credits": request.num_credits,
                "credit_type": credit_type,
                "status": "created",
                "description": f"Purchase {request.num_credits} AI interview credit(s)",
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow(),
            }
            await payments_collection.insert_one(payment_doc)
            return {
                "success": True,
                "payment_method": "paypal",
                "order_id": result["order_id"],
                "approval_url": result["approval_url"],
                "amount": amount_usd,
                "num_credits": request.num_credits,
            }

    except HTTPException:
        raise
    except ValueError as e:
        if "RAZORPAY" in str(e):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Razorpay is not configured",
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
    except Exception as e:
        err_msg = str(e)
        print(f"❌ Error creating AI credit purchase order: {e}")
        if (
            "razorpay" in err_msg.lower()
            or "invalid" in err_msg.lower()
            or "unauthorized" in err_msg.lower()
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=err_msg,
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating AI credit payment order: {err_msg}",
        )

@app.post("/api/payments/capture-order")
async def capture_order_endpoint(
    request: CaptureOrderRequest,
    current_user: dict = Depends(get_current_user)
):
    """Capture payment and add credits to organization. Supports PayPal (capture) and Razorpay (verify)."""
    try:
        # Find payment record
        payment = await payments_collection.find_one({
            "order_id": request.order_id,
            "org_email": request.org_email
        })
        
        if not payment:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Payment record not found"
            )
        
        if payment.get("status") == "completed":
            # Return what was purchased and current balance for that type
            org_owner = await users_collection.find_one({"email": request.org_email})
            if not org_owner:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Organization owner not found"
                )
            completed_credit_type = payment.get("credit_type", "job_post")
            num_added = payment.get("num_credits", 0)
            if completed_credit_type == "ai_interview":
                total_credits = org_owner.get("ai_interview_credits", 0)
            else:
                total_credits = org_owner.get("credits", 0)
            return {
                "success": True,
                "message": "Payment already completed",
                "credits_added": num_added,
                "total_credits": total_credits,
                "credit_type": completed_credit_type,
            }
        
        payment_provider = payment.get("payment_provider", "paypal")
        num_credits = payment.get("num_credits", 0)
        credit_type = payment.get("credit_type", "job_post")

        if payment_provider == "razorpay":
            # Razorpay: verify signature then mark completed and add credits
            if not request.payment_id or not request.signature:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Razorpay payment requires payment_id and signature for verification"
                )
            if not verify_razorpay_signature(
                order_id=request.order_id,
                payment_id=request.payment_id,
                signature=request.signature,
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Razorpay signature verification failed"
                )
            _flip = await payments_collection.update_one(
                {"order_id": request.order_id, "status": {"$ne": "completed"}},
                {
                    "$set": {
                        "status": "completed",
                        "razorpay_payment_id": request.payment_id,
                        "updated_at": datetime.utcnow()
                    }
                }
            )
        else:
            # PayPal: capture order
            capture_result = await capture_payment_order(request.order_id)
            if capture_result.get("status") != "completed":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Payment capture failed: {capture_result.get('status')}"
                )
            _flip = await payments_collection.update_one(
                {"order_id": request.order_id, "status": {"$ne": "completed"}},
                {
                    "$set": {
                        "status": "completed",
                        "paypal_capture_id": capture_result.get("capture_id"),
                        "updated_at": datetime.utcnow()
                    }
                }
            )
        
        if _flip.modified_count == 0:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="This payment has already been processed.")

        # Add credits to organization owner's account
        org_owner = await users_collection.find_one({"email": request.org_email})
        if not org_owner:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Organization owner not found"
            )

        # Decide which credit bucket to increment
        if credit_type == "ai_interview":
            current_ai_credits = org_owner.get("ai_interview_credits", 0)
            new_ai_credits = current_ai_credits + num_credits
            update_fields = {
                "ai_interview_credits": new_ai_credits,
                "updated_at": datetime.utcnow(),
            }
            total_credits = new_ai_credits
        else:
            current_credits = org_owner.get("credits", 0)
            new_credits = current_credits + num_credits
            update_fields = {
                "credits": new_credits,
                "updated_at": datetime.utcnow(),
            }
            total_credits = new_credits

        _bucket = "ai_interview_credits" if credit_type == "ai_interview" else "credits"
        _after = await users_collection.find_one_and_update(
            {"email": request.org_email},
            {"$inc": {_bucket: num_credits}, "$set": {"updated_at": datetime.utcnow()}},
            return_document=ReturnDocument.AFTER,
        )
        total_credits = (_after or {}).get(_bucket, total_credits)

        return {
            "success": True,
            "message": "Payment captured and credits added successfully",
            "credits_added": num_credits,
            "total_credits": total_credits,
            "credit_type": credit_type,
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error capturing payment: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error capturing payment: {str(e)}"
        )

@app.get("/api/organization/credits")
async def get_organization_credits(
    current_user: dict = Depends(get_current_user)
):
    """Get organization's current credits (visible to all org members)"""
    try:
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )
        
        org_email = get_org_email(current_user)
        org_owner = await users_collection.find_one({"email": org_email})
        
        if not org_owner:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Organization not found"
            )
        
        credits = org_owner.get("credits", 0)
        ai_credits = org_owner.get("ai_interview_credits", 0)
        
        return {
            "success": True,
            "credits": credits,
            "ai_interview_credits": ai_credits,
            "org_email": org_email
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching credits: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/api/organization/payment-history")
async def get_payment_history(
    current_user: dict = Depends(get_current_user)
):
    """Get payment transaction history for organization (owner only)"""
    try:
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )
        
        # Only organization owners can view payment history
        if not is_org_owner(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organization owners can view payment history"
            )
        
        org_email = get_org_email(current_user)
        
        # Debug: Log what we're searching for
        print(f"🔍 [PAYMENT HISTORY] Searching for payments with org_email: {org_email}")
        
        # Get all payments for this organization (including all statuses)
        # Try matching both org_email and email fields to catch all payments
        # Only real transactions: paid purchases and credit used/returned rows (all "completed").
        # A "created" row is a checkout the person opened but cancelled or never paid - not a payment.
        query = {
            "$or": [
                {"org_email": org_email},
                {"email": org_email}  # Fallback for old payment records
            ],
            "status": "completed",
        }
        
        payments_cursor = payments_collection.find(query).sort("created_at", -1)  # Most recent first
        
        transactions = []
        async for payment in payments_cursor:
            # Convert ObjectId to string
            payment["_id"] = str(payment["_id"])
            
            # Format the transaction data
            transaction = {
                "id": str(payment["_id"]),
                "order_id": payment.get("order_id"),
                "amount": payment.get("amount", 0),
                "currency": payment.get("currency", "USD"),
                "num_credits": payment.get("num_credits", 0),
                "description": payment.get("description", ""),
                "type": payment.get("type", "purchase"),
                "credit_type": payment.get("credit_type", "job_post"),
                "job_id": payment.get("job_id"),
                "status": payment.get("status", "unknown"),
                "created_at": payment.get("created_at"),
                "updated_at": payment.get("updated_at"),
                "paypal_capture_id": payment.get("paypal_capture_id")
            }
            transactions.append(transaction)
        
        # Debug: Log what we found
        print(f"🔍 [PAYMENT HISTORY] Found {len(transactions)} payments for org_email: {org_email}")
        if transactions:
            print(f"   Statuses: {[t['status'] for t in transactions]}")
        
        return {
            "success": True,
            "transactions": transactions,
            "total_transactions": len(transactions)
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching payment history: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

# ==================== ORGANIZATION JOB POSTING ENDPOINTS ====================

# Applicant intake limit pricing (job credits -> max candidates)
# Model: 50 applicants consume 1 job credit (rounded up).
DEFAULT_APPLICANT_LIMIT = 50


async def _record_credit_event(org_email: str, credits: int, description: str, credit_type: str = "job_post",
                               job_id: Optional[str] = None) -> None:
    """Add a line to the company's transaction history for credits used (negative) or returned (positive)."""
    if not credits:
        return
    try:
        await payments_collection.insert_one({
            "org_email": org_email, "type": "refund" if credits > 0 else "usage", "credit_type": credit_type,
            "num_credits": int(credits), "amount": 0, "currency": "", "status": "completed",
            "description": description, "job_id": job_id,
            "created_at": datetime.utcnow(), "updated_at": datetime.utcnow(),
        })
    except Exception as e:
        print(f"⚠️ Could not record credit event: {e}")


def get_applicant_limit_credits(limit: int) -> int:
    """
    Map an applicant limit to the number of job credits required.
    Current model: 50 applicants = 1 credit (ceil).
    """
    try:
        limit_int = int(limit or 0)
    except Exception:
        limit_int = DEFAULT_APPLICANT_LIMIT

    if limit_int <= 0:
        limit_int = DEFAULT_APPLICANT_LIMIT

    # 50 applicants per credit, rounded up
    return (limit_int + 49) // 50


WORK_MODES = ("onsite", "remote", "hybrid")


def normalize_work_mode(work_mode: Optional[str], office_days: Optional[int]) -> Tuple[str, Optional[int]]:
    """Validate work mode. Office days (1-5 per week) only apply to hybrid jobs."""
    mode = (work_mode or "onsite").strip().lower().replace("-", "").replace(" ", "")
    if mode in ("onsite", "office", "inoffice"):
        mode = "onsite"
    if mode not in WORK_MODES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Work mode must be On-site, Remote or Hybrid.")
    if mode != "hybrid":
        return mode, None
    try:
        days = int(office_days) if office_days not in (None, "") else None
    except (TypeError, ValueError):
        days = None
    if days is None or not 1 <= days <= 5:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="For hybrid jobs, enter office days per week (1 to 5).")
    return mode, days


def work_mode_label(job: dict) -> str:
    mode = (job or {}).get("work_mode") or ""
    if mode == "remote":
        return "Remote"
    if mode == "hybrid":
        d = job.get("office_days")
        return f"Hybrid ({d} day{'s' if d != 1 else ''} in office per week)" if d else "Hybrid"
    if mode == "onsite":
        return "On-site"
    return ""


class JobPostData(BaseModel):
    role: str
    location: str
    number_of_openings: int
    application_close_date: str
    job_package_lpa: float
    job_type: str  # "full_time", "internship", "unpaid"
    notes: Optional[str] = ""

@app.post("/api/organization-jobpost")
async def create_job_post(
    role: str = Form(...),
    location: str = Form(...),
    number_of_openings: int = Form(...),
    application_close_date: str = Form(...),
    job_package_lpa_min: Optional[float] = Form(None),
    job_package_lpa_max: Optional[float] = Form(None),
    job_package_lpa: Optional[float] = Form(None),  # legacy single value; used if min/max not provided
    job_type: str = Form(...),
    notes: Optional[str] = Form(""),
    applicant_limit: Optional[int] = Form(None),
    work_mode: Optional[str] = Form("onsite"),
    office_days: Optional[str] = Form(None),
    jd_file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user)
):
    """
    Create job posting with file upload (Protected)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        work_mode_val, office_days_val = normalize_work_mode(work_mode, office_days)
        _require_future_close_date(application_close_date)

        # Get organization email (owner's email)
        org_email = get_org_email(current_user)
        
        # Check credits before posting
        org_owner = await users_collection.find_one({"email": org_email})
        if not org_owner:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Organization not found"
            )
        
        current_credits = org_owner.get("credits", 0)

        # Resolve applicant_limit and required credits (defaults to 50 -> 1 credit)
        if applicant_limit is None or applicant_limit <= 0:
            applicant_limit = DEFAULT_APPLICANT_LIMIT
        credits_required = get_applicant_limit_credits(applicant_limit)

        if current_credits < credits_required:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Insufficient credits. Required {credits_required} credit(s) for this applicant limit, but you have {current_credits}. Please purchase more credits to post this job."
            )

        # Get organization data for company info
        org_data = await organization_data_collection.find_one({
            "email": org_email
        })

        if not org_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Organization profile not found. Please complete your profile first."
            )

        # Check if organization has employees (required for AI notes feature)
        employees_details = org_data.get("employees_details", [])
        if not employees_details or len(employees_details) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please add at least one employee to your organization profile before posting a job. This is required for AI-powered candidate comparison and notes."
            )

        # Handle file upload (S3 only)
        file_path = ""
        if jd_file and jd_file.filename:
            file_ext = os.path.splitext(jd_file.filename)[1] or ".pdf"
            content = await jd_file.read()
            try:
                file_path = upload_bytes_to_s3(
                    content,
                    key_prefix="jds",
                    file_extension=file_ext,
                    content_type=jd_file.content_type or "application/pdf",
                )
            except ValueError as e:
                print(f"❌ S3 not configured: {e}")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="File storage (S3) is not configured. Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, S3_BUCKET_NAME and AWS_REGION in .env."
                )

        # Resolve package: range (min/max) or legacy single value
        if job_package_lpa_min is not None and job_package_lpa_max is not None:
            pkg_min, pkg_max = float(job_package_lpa_min), float(job_package_lpa_max)
            if job_type != "unpaid" and (pkg_min < 0 or pkg_max < 0):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Job package must be non-negative for paid positions."
                )
            if pkg_min > pkg_max:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Min LPA cannot be greater than Max LPA."
                )
            if job_type == "unpaid" and (pkg_min != 0 or pkg_max != 0):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Job package must be 0 for unpaid positions."
                )
            job_package_lpa_min_val, job_package_lpa_max_val = pkg_min, pkg_max
            job_package_lpa_val = pkg_max  # for backward compat
        elif job_package_lpa is not None:
            pkg = float(job_package_lpa)
            if job_type != "unpaid" and pkg < 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Job package must be non-negative for paid positions."
                )
            if job_type == "unpaid" and pkg != 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Job package must be 0 for unpaid positions."
                )
            job_package_lpa_min_val = job_package_lpa_max_val = pkg
            job_package_lpa_val = pkg
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide either job_package_lpa_min and job_package_lpa_max, or job_package_lpa."
            )

        # Generate job ID
        job_id = f"job_{uuid.uuid4()}"

        # Create job document
        job_doc = {
            "job_id": job_id,
            "company": {
                "name": org_data.get("name", current_user.get("name", "")),
                "email": org_email
            },
            "created_by": current_user["email"],  # Track who created the job
            "role": role,
            "file_path": file_path,
            "location": location,
            "number_of_openings": number_of_openings,
            "application_close_date": application_close_date,
            "job_package_lpa_min": job_package_lpa_min_val,
            "job_package_lpa_max": job_package_lpa_max_val,
            "job_package_lpa": job_package_lpa_val,  # backward compat
            "job_type": job_type,
            "notes": notes,
            "work_mode": work_mode_val,
            "office_days": office_days_val,
            "applied_candidates": [],
            "applicant_limit": applicant_limit,
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow()
        }

        # Save to open-jobs collection
        result = await open_jobs_collection.insert_one(job_doc)

        # Deduct credits after successful job creation (based on applicant_limit tier).
        # Atomic: two posts at the same time can never spend the same credit twice.
        _after = await users_collection.find_one_and_update(
            {"email": org_email, "credits": {"$gte": credits_required}},
            {"$inc": {"credits": -credits_required}, "$set": {"updated_at": datetime.utcnow()}},
            return_document=ReturnDocument.AFTER,
        )
        if not _after:
            await open_jobs_collection.delete_one({"job_id": job_id})
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="Not enough credits to post this job. Please buy credits.")
        new_credits = _after.get("credits", 0)
        await _record_credit_event(org_email, -credits_required,
                                   f"Posted job '{role}' (up to {applicant_limit} applicants)", "job_post", job_id)

        print(f"✅ [POST /api/organization-jobpost] Job created: {job_id}, Credits remaining: {new_credits}")

        return {
            "success": True,
            "message": "Job posting created successfully",
            "job_id": job_id,
            "credits_remaining": new_credits
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error creating job post: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating job post: {str(e)}"
        )


@app.get("/api/organization-jobpost")
async def get_organization_jobs(current_user: dict = Depends(get_current_user)):
    """
    Get organization's job postings (Protected)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        # Expired jobs are moved to ongoing by a background task (see _job_status_scheduler)

        # Build query based on user role
        org_email = get_org_email(current_user)
        query = {"company.email": org_email}
        
        # If member, filter to only their jobs
        if is_org_member(current_user):
            query["created_by"] = current_user["email"]

        # Get open jobs for this organization
        jobs_cursor = open_jobs_collection.find(query).sort("created_at", -1)

        jobs = []
        async for job in jobs_cursor:
            # Convert ObjectId to string
            job["_id"] = str(job["_id"])


            jobs.append(job)

        await _fill_candidate_statuses(jobs)
        return {
            "success": True,
            "jobs": jobs,
            "user_role": current_user.get("role", "owner")  # Include role in response
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching job posts: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.patch("/api/organization-jobpost/{job_id}/update-date")
async def update_job_application_date(
    job_id: str,
    application_close_date: str = Body(..., embed=True),
    current_user: dict = Depends(get_current_user),
):
    """
    Update application close date for an open job (org-only).
    """
    if current_user.get("user_type") != "organization":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only organizations can update job dates",
        )

    org_email = get_org_email(current_user)

    # Only allow changing date on open jobs for this org
    job = await open_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or not open",
        )

    if not can_edit_job(job, current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You don't have permission to manage this job")
    _require_future_close_date(application_close_date)
    application_close_date = str(application_close_date).strip()[:10]
    await open_jobs_collection.update_one(
        {"job_id": job_id, "company.email": org_email},
        {
            "$set": {
                "application_close_date": application_close_date,
                "updated_at": datetime.utcnow(),
            }
        },
    )

    return {"success": True, "message": "Application close date updated"}


@app.post("/api/organization-jobpost/{job_id}/pause")
async def pause_job_applications(
    job_id: str,
    paused: bool = Body(..., embed=True),
    current_user: dict = Depends(get_current_user),
):
    """Pause or resume new applications for an open job (date and limit stay the same)."""
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can manage jobs")
    org_email = get_org_email(current_user)
    job = await open_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found or not open")
    if not can_edit_job(job, current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You don't have permission to manage this job")
    await open_jobs_collection.update_one(
        {"job_id": job_id, "company.email": org_email},
        {"$set": {"applications_paused": bool(paused),
                  "applications_paused_at": datetime.utcnow() if paused else None,
                  "updated_at": datetime.utcnow()}})
    return {"success": True, "applications_paused": bool(paused),
            "message": "Applications paused" if paused else "Applications resumed"}


@app.post("/api/organization-jobpost/{job_id}/increase-limit")
async def increase_job_applicant_limit(
    job_id: str,
    new_applicant_limit: int = Body(..., embed=True),
    current_user: dict = Depends(get_current_user),
):
    """
    Increase applicant intake limit for an open job.
    Deducts extra job credits according to get_applicant_limit_credits.
    """
    if current_user.get("user_type") != "organization":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only organizations can modify applicant limits",
        )

    if new_applicant_limit <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New applicant limit must be positive",
        )

    org_email = get_org_email(current_user)

    job = await open_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or not open",
        )
    if not can_edit_job(job, current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You don't have permission to manage this job")

    # Current applicants and current limit
    current_count = len(job.get("applied_candidates") or [])
    current_limit = job.get("applicant_limit") or DEFAULT_APPLICANT_LIMIT

    if new_applicant_limit <= current_limit:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New limit must be greater than current limit",
        )

    if new_applicant_limit < current_count:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New limit cannot be less than current applicant count",
        )

    # Credits: only pay for the extra capacity
    org_owner = await users_collection.find_one({"email": org_email})
    if not org_owner:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found",
        )

    current_credits = org_owner.get("credits", 0)
    old_required = get_applicant_limit_credits(current_limit)
    new_required = get_applicant_limit_credits(new_applicant_limit)
    extra_required = max(0, new_required - old_required)

    if extra_required > 0 and current_credits < extra_required:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Insufficient credits. Need {extra_required} additional credit(s) "
                f"to increase the intake limit, but you have {current_credits}."
            ),
        )

    # Deduct extra credits
    if extra_required > 0:
        _paid = await users_collection.update_one(
            {"email": org_email, "credits": {"$gte": extra_required}},
            {"$inc": {"credits": -extra_required}, "$set": {"updated_at": datetime.utcnow()}},
        )
        if _paid.modified_count == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="Not enough credits to increase the limit. Please buy credits.")
        await _record_credit_event(org_email, -extra_required,
                                   f"Raised intake limit for '{job.get('role', 'job')}' from {current_limit} to {new_applicant_limit}",
                                   "job_post", job_id)

    # Update job with new limit
    await open_jobs_collection.update_one(
        {"job_id": job_id, "company.email": org_email},
        {
            "$set": {
                "applicant_limit": new_applicant_limit,
                "updated_at": datetime.utcnow(),
            }
        },
    )

    return {
        "success": True,
        "message": "Applicant intake limit increased",
        "new_applicant_limit": new_applicant_limit,
    }


@app.post("/api/organization-jobpost/{job_id}/decrease-limit")
async def decrease_job_applicant_limit(
    job_id: str,
    new_applicant_limit: int = Body(..., embed=True),
    current_user: dict = Depends(get_current_user),
):
    """Lower the applicant limit of an open job. It can never go below the people who already applied.
    Unused credits (50 applicants = 1 credit) go back to the company and are shown in the transaction history."""
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can modify applicant limits")
    org_email = get_org_email(current_user)
    job = await open_jobs_collection.find_one({"job_id": job_id, "company.email": org_email})
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found or not open")
    if not can_edit_job(job, current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You don't have permission to manage this job")
    current_limit = job.get("applicant_limit") or DEFAULT_APPLICANT_LIMIT
    applied_now = len(job.get("applied_candidates") or [])
    if new_applicant_limit >= current_limit:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="The new limit must be lower than the current limit.")
    if new_applicant_limit < max(1, applied_now):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"{applied_now} people have already applied, so the limit cannot be lower than {max(1, applied_now)}.")
    # one safe step: only lower it if nobody pushed the count above the new limit in the meantime
    res = await open_jobs_collection.update_one(
        {"job_id": job_id, "company.email": org_email, "applicant_limit": job.get("applicant_limit"),
         "$expr": {"$lte": [{"$size": {"$ifNull": ["$applied_candidates", []]}}, new_applicant_limit]}},
        {"$set": {"applicant_limit": new_applicant_limit, "updated_at": datetime.utcnow()}},
    )
    if res.modified_count == 0:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail="New applications arrived while saving. Please refresh and try again.")
    refund = max(0, get_applicant_limit_credits(current_limit) - get_applicant_limit_credits(new_applicant_limit))
    if refund:
        await users_collection.update_one({"email": org_email},
                                          {"$inc": {"credits": refund}, "$set": {"updated_at": datetime.utcnow()}})
        await _record_credit_event(org_email, refund,
                                   f"Intake limit for '{job.get('role', 'job')}' lowered from {current_limit} to {new_applicant_limit} - unused credits returned",
                                   "job_post", job_id)
    return {"success": True, "new_applicant_limit": new_applicant_limit, "credits_returned": refund,
            "message": (f"Limit lowered to {new_applicant_limit}. {refund} credit{'s' if refund != 1 else ''} returned."
                        if refund else f"Limit lowered to {new_applicant_limit}. No credits returned (same credit tier).")}


@app.put("/api/organization-jobpost/{job_id}/close")
async def close_job_posting(
    job_id: str,
    current_user: dict = Depends(get_current_user)
):
    """
    Move job from ongoing-jobs to closed-jobs collection (Protected)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        org_email = get_org_email(current_user)
        
        # Find the job in ongoing-jobs collection
        job = await ongoing_jobs_collection.find_one({
            "job_id": job_id,
            "company.email": org_email
        })

        if not job:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found or not in ongoing status"
            )
        
        # Check permission
        if not can_edit_job(job, current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You don't have permission to close this job"
            )

        # Convert ObjectId to string for transfer
        job["_id"] = str(job["_id"])
        job["closed_at"] = datetime.utcnow()

        # Move to closed-jobs collection
        await closed_jobs_collection.insert_one(job)

        # Remove from ongoing-jobs collection
        await ongoing_jobs_collection.delete_one({"job_id": job_id})

        print(f"✅ [PUT /api/organization-jobpost/{job_id}/close] Job closed: {job_id}")

        return {
            "success": True,
            "message": "Job posting closed successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error closing job post: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error closing job post: {str(e)}"
        )


@app.put("/api/organization-jobpost/{job_id}/applicant/{candidate_email}/status")
async def update_applicant_status(
    job_id: str,
    candidate_email: str,
    status_data: Dict[str, Any] = Body(...),
    current_user: dict = Depends(get_current_user)
):
    """
    Update applicant status in job-applied collection and job's applied_candidates array (Protected)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        new_status = status_data.get("status")
        valid_statuses = ["applied", "decision_pending", "decision_pending_review", "selected_for_interview", "rejected", "selected", "processing", "invitation_sent", "hr_decision_pending", "on_hold"]
        if not new_status or new_status not in valid_statuses:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status. Must be one of: {', '.join(valid_statuses)}"
            )

        org_email = get_org_email(current_user)
        
        # Find the job to check permissions
        job = None
        for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
            job = await collection.find_one({
                "job_id": job_id,
                "company.email": org_email
            })
            if job:
                break
        
        if not job:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found"
            )
        
        # Check permission
        if not can_edit_job(job, current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You don't have permission to update applicants for this job"
            )

        _before = await job_applied_collection.find_one({"job_id": job_id, "email": candidate_email}, {"status": 1})
        _old_status = (_before or {}).get("status")

        # Update status in job-applied collection
        result_applied = await job_applied_collection.update_one(
            {"job_id": job_id, "email": candidate_email},
            {"$set": {"status": new_status, "updated_at": datetime.utcnow()}}
        )

        # Update status in the job's applied_candidates array
        # Check all three collections (open, ongoing, closed)
        collections = [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]

        updated = False
        for collection in collections:
            result_job = await collection.update_one(
                {
                    "job_id": job_id,
                    "company.email": org_email,
                    "applied_candidates.email": candidate_email
                },
                {
                    "$set": {
                        "applied_candidates.$.status": new_status,
                        "applied_candidates.$.updated_at": datetime.utcnow()
                    }
                }
            )

            if result_job.modified_count > 0:
                updated = True
                break

        if result_applied.modified_count == 0 and not updated:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Applicant not found in this job"
            )

        print(f"✅ [PUT /api/organization-jobpost/{job_id}/applicant/{candidate_email}/status] Status updated to: {new_status}")

        # Email the candidate for decisions they should know about
        if new_status != _old_status:
            _event = None
            if new_status == "rejected":
                _event = "rejected"
            elif new_status == "selected":
                _event = "selected"
            elif new_status == "on_hold":
                _event = "on_hold"
            elif new_status == "selected_for_interview" and _old_status in (None, "applied", "processing", "decision_pending", "decision_pending_review"):
                _event = "shortlisted"
            if _event:
                await _notify_candidate_for_job(job_id, candidate_email, _event)

        return {
            "success": True,
            "message": "Applicant status updated successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error updating applicant status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error updating applicant status: {str(e)}"
        )


@app.get("/api/organization-jobpost/ongoing")
async def get_ongoing_job_posts(current_user: dict = Depends(get_current_user)):
    """
    Get organization's ongoing job postings (Protected)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        # Build query based on user role
        org_email = get_org_email(current_user)
        query = {"company.email": org_email}
        
        # If member, filter to only their jobs
        if is_org_member(current_user):
            query["created_by"] = current_user["email"]

        # Get ongoing jobs for this organization
        jobs_cursor = ongoing_jobs_collection.find(query).sort("created_at", -1)

        jobs = []
        async for job in jobs_cursor:
            # Convert ObjectId to string
            job["_id"] = str(job["_id"])


            jobs.append(job)

        await _fill_candidate_statuses(jobs)
        return {
            "success": True,
            "jobs": jobs
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching ongoing job posts: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


async def _require_org_job(job_id: str, current_user: dict) -> dict:
    """The job must belong to the caller's organization (members: only jobs they created)."""
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can access this endpoint")
    job = await _find_job_any_state(job_id)
    if not job or (job.get("company") or {}).get("email") != get_org_email(current_user):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    if not can_edit_job(job, current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You don't have permission to manage this job")
    return job


# Candidates in these states are out of the interview flow: old links must not bring them back.
_CLOSED_CANDIDATE_STATUSES = ("rejected", "offer_sent", "offer_accepted")


def _ist_today_str() -> str:
    return (datetime.utcnow() + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d")


def _require_future_close_date(value: str) -> None:
    """Close date must be a real YYYY-MM-DD date, today (IST) or later."""
    try:
        d = datetime.strptime(str(value or "").strip()[:10], "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Enter a valid application close date.")
    if d < _ist_today_str():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Application close date cannot be in the past.")


@app.get("/api/organization-jobpost/{job_id}/applicants")
async def get_job_applicants(
    job_id: str,
    current_user: dict = Depends(get_current_user)
):
    """
    Get all applicants for a specific job with their details from job-applied collection (Protected).
    Uses batched queries (one per collection) instead of several queries per applicant.
    """
    try:
        await _require_org_job(job_id, current_user)

        applicants = []
        async for applicant in job_applied_collection.find({"job_id": job_id}).sort("applied_at", -1):
            applicant["_id"] = str(applicant["_id"])
            applicants.append(applicant)
        emails = [a.get("email", "") for a in applicants]

        # Profiles (one query)
        profiles = {}
        async for prof in user_data_collection.find(
            {"user_email": {"$in": emails}},
            {"_id": 0, "user_email": 1, "name": 1, "fullName": 1, "location": 1, "phone": 1, "gender": 1,
             "dob": 1, "resumeUrl": 1, "resume_url": 1, "parsed_resume_data": 1, "profilePhotoUrl": 1},
        ):
            profiles[prof.get("user_email")] = prof

        # Latest interview invite per candidate (one query; prefer non-cancelled)
        latest_invite, latest_any_invite = {}, {}
        invited = [a.get("email") for a in applicants if a.get("status") == "invitation_sent"]
        if invited:
            async for w in interview_webhook_collection.find(
                {"job_id": job_id, "applicantEmail": {"$in": invited}}
            ).sort("created_at", -1):
                em = w.get("applicantEmail")
                latest_any_invite.setdefault(em, w)
                if w.get("status") != "cancelled":
                    latest_invite.setdefault(em, w)

        # Latest offer per candidate (one query)
        latest_offer = {}
        offered = [a.get("email") for a in applicants if a.get("status") in ("offer_sent", "offer_accepted", "rejected")]
        if offered:
            async for ow in offer_webhook_collection.find(
                {"job_id": job_id, "applicantEmail": {"$in": offered}}
            ).sort("created_at", -1):
                latest_offer.setdefault(ow.get("applicantEmail"), ow)

        for applicant in applicants:
            applicant.pop("track_token", None)
            email = applicant.get("email", "")
            user_profile = profiles.get(email)
            if not user_profile:
                applicant["profile"] = {
                    "name": applicant.get("name", ""), "email": email, "phone": applicant.get("phone", ""),
                    "location": "", "resume_url": applicant.get("resume_url", ""),
                    "parsed_resume_data": applicant.get("parsed_resume_data"),
                    "additional_details": applicant.get("additional_details", ""),
                }
            if user_profile:
                applicant["profile"] = {
                    "name": user_profile.get("name") or user_profile.get("fullName") or applicant.get("name", ""),
                    "email": user_profile.get("user_email", email),
                    "location": user_profile.get("location", ""),
                    "phone": user_profile.get("phone", ""),
                    "gender": user_profile.get("gender", ""),
                    "dob": user_profile.get("dob", ""),
                    "photo_url": user_profile.get("profilePhotoUrl", ""),
                    "resume_url": user_profile.get("resumeUrl", user_profile.get("resume_url", "")),
                    "parsed_resume_data": user_profile.get("parsed_resume_data"),
                    "additional_details": applicant.get("additional_details", "")
                }

            if applicant.get("status") == "invitation_sent":
                webhook_data = latest_invite.get(email) or latest_any_invite.get(email)
                if webhook_data:
                    if not applicant.get("ongoing_rounds"):
                        applicant["ongoing_rounds"] = []
                    invitation_round = {
                        "round": webhook_data.get("round"),
                        "team": webhook_data.get("team"),
                        "location_type": webhook_data.get("location_type", "online"),
                        "is_ai_interview": bool(webhook_data.get("is_ai_interview")),
                        "status": "invitation_sent",
                        "webhook_id": webhook_data.get("webhook_id"),
                        "sent_at": webhook_data.get("created_at")
                    }
                    if webhook_data.get("status") == "submitted":
                        invitation_round.update({
                            "interviewer_name": webhook_data.get("interviewer_name"),
                            "interviewer_email": webhook_data.get("interviewer_email"),
                            "interview_date": webhook_data.get("selected_date"),
                            "interview_time": webhook_data.get("selected_time"),
                            "meeting_link": webhook_data.get("meeting_link"),
                            "location": webhook_data.get("location"),
                            "scheduled_at": webhook_data.get("submitted_at"),
                            "status": "scheduled"
                        })
                    applicant["ongoing_rounds"].append(invitation_round)

            offer_webhook = latest_offer.get(email)
            if offer_webhook:
                applicant["offer_letter_path"] = offer_webhook.get("offer_letter_path")
                applicant["offer_responded_at"] = offer_webhook.get("responded_at")

        _reviews = {}
        async for _rv in review_requests_collection.find({"job_id": job_id}, {"_id": 0, "applicant_email": 1, "reviewer_email": 1, "status": 1, "created_at": 1, "decision": 1}).sort("created_at", 1):
            _reviews[_rv.get("applicant_email")] = _rv  # latest wins
        for applicant in applicants:
            _rv = _reviews.get(applicant.get("email"))
            if _rv:
                applicant["review_request"] = {"reviewer_email": _rv.get("reviewer_email"), "status": _rv.get("status"),
                                               "decision": _rv.get("decision"), "requested_at": _rv.get("created_at")}
            for _r in applicant.get("ongoing_rounds") or []:
                if isinstance(_r, dict) and "meeting_link" in _r:
                    _r["meeting_link"] = _real_meet_link(_r.get("meeting_link"))
        return {
            "success": True,
            "applicants": applicants
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching job applicants: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


_PRIVATE_PROFILE_FIELDS = {"_id", "password", "hashed_password", "updated_at", "created_at"}


def _profile_from_resume(applied: dict) -> dict:
    """Profile view for candidates without a PRISM account (Quick Apply / added by HR)."""
    pr = applied.get("parsed_resume_data") or {}

    def ok(v):
        return v and str(v).strip().lower() != "info not available in resume"

    def lst(v):
        if isinstance(v, list):
            return [x for x in v if ok(x)]
        return [x.strip() for x in str(v).split(",") if ok(x.strip())] if ok(v) else []

    exp = []
    for i, e in enumerate(pr.get("Experience") or []):
        if isinstance(e, dict) and (ok(e.get("Company")) or ok(e.get("Role"))):
            exp.append({"id": str(i), "company": e.get("Company") if ok(e.get("Company")) else "",
                        "role": e.get("Role") if ok(e.get("Role")) else "",
                        "description": " ".join(x for x in [e.get("Duration"), e.get("Description")] if ok(x))})
    edu = []
    for i, e in enumerate(pr.get("Education") or []):
        if isinstance(e, dict) and (ok(e.get("College")) or ok(e.get("Degree"))):
            edu.append({"id": str(i), "institute": e.get("College") if ok(e.get("College")) else "",
                        "degree": e.get("Degree") if ok(e.get("Degree")) else "",
                        "specialization": e.get("Specialization") if ok(e.get("Specialization")) else "",
                        "gradeValue": e.get("Grade") if ok(e.get("Grade")) else ""})
    loc = ", ".join(x for x in [pr.get("City"), pr.get("State"), pr.get("Country")] if ok(x))
    return {
        "name": applied.get("name", ""), "user_email": applied.get("email", ""), "phone": applied.get("phone", ""),
        "location": loc, "skills": lst(pr.get("Skills")), "experience": exp, "education": edu,
        "certifications": [{"id": str(i), "name": c} for i, c in enumerate(lst(pr.get("Certifications")))],
        "resumeUrl": applied.get("resume_url", ""), "source": applied.get("source", ""),
        "from_resume": True,
    }


@app.get("/api/organization-jobpost/{job_id}/applicant/{candidate_email}/profile")
async def get_applicant_full_profile(
    job_id: str,
    candidate_email: str,
    current_user: dict = Depends(get_current_user)
):
    """Full candidate profile (as the candidate filled it) for a candidate who applied to this org's job."""
    await _require_org_job(job_id, current_user)
    applied = await job_applied_collection.find_one({"job_id": job_id, "email": candidate_email})
    if not applied:
        raise HTTPException(status_code=404, detail="This candidate has not applied to this job")
    import re as _re
    prof = await user_data_collection.find_one(
        {"user_email": {"$regex": f"^{_re.escape(candidate_email)}$", "$options": "i"}}) or {}
    profile = {k: v for k, v in prof.items() if k not in _PRIVATE_PROFILE_FIELDS}
    if not prof:
        profile = _profile_from_resume(applied)
    else:
        # The candidate has a PRISM account but may not have filled every section (e.g. Quick Apply first,
        # account later, or resume uploaded without editing the profile): fill only the EMPTY sections
        # from their resume, and say so in the popup.
        resume_view = _profile_from_resume({
            **applied,
            "parsed_resume_data": prof.get("parsed_resume_data") or applied.get("parsed_resume_data") or {},
        })
        filled = []
        for key in ("skills", "experience", "education", "certifications", "location"):
            if not profile.get(key) and resume_view.get(key):
                profile[key] = resume_view[key]
                filled.append(key)
        if filled:
            profile["filled_from_resume"] = filled
    profile.setdefault("name", applied.get("name", ""))
    profile.setdefault("user_email", candidate_email)
    return {
        "success": True,
        "profile": profile,
        "application": {
            "status": applied.get("status"),
            "applied_at": applied.get("applied_at"),
            "resume_url": applied.get("resume_url"),
            "previous_rounds": applied.get("previous_rounds") or [],
        },
    }


@app.get("/api/organization-jobpost/closed")
async def get_closed_job_posts(current_user: dict = Depends(get_current_user)):
    """
    Get organization's closed job postings (Protected)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        # Build query based on user role
        org_email = get_org_email(current_user)
        query = {"company.email": org_email}
        
        # If member, filter to only their jobs
        if is_org_member(current_user):
            query["created_by"] = current_user["email"]

        # Get closed jobs for this organization
        jobs_cursor = closed_jobs_collection.find(query).sort("closed_at", -1)

        jobs = []
        async for job in jobs_cursor:
            # Convert ObjectId to string
            job["_id"] = str(job["_id"])


            jobs.append(job)

        await _fill_candidate_statuses(jobs)
        for job in jobs:
            job["offer_accepted_count"] = sum(
                1 for c in (job.get("applied_candidates") or []) if c.get("status") == "offer_accepted"
            )

        return {
            "success": True,
            "jobs": jobs
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching closed job posts: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ==================== JOB STATUS MANAGEMENT ====================

async def move_expired_jobs_to_ongoing():
    """
    Background task to move jobs from open-jobs to ongoing-jobs when application deadline has passed
    """
    try:
        # Today's date in India; a job stays open through its whole close date
        today = _ist_today_str()

        # Expired jobs: close date is before today
        expired_jobs_cursor = open_jobs_collection.find({
            "application_close_date": {"$lt": today}
        })

        moved_count = 0
        async for job in expired_jobs_cursor:
            # Convert ObjectId to string for transfer
            job["_id"] = str(job["_id"])
            job["moved_to_ongoing_at"] = datetime.utcnow()

            # Move to ongoing-jobs collection
            await ongoing_jobs_collection.insert_one(job)

            # Remove from open-jobs collection
            await open_jobs_collection.delete_one({"job_id": job["job_id"]})

            moved_count += 1

        if moved_count > 0:
            print(f"✅ Moved {moved_count} expired jobs to ongoing-jobs collection")

        return moved_count

    except Exception as e:
        print(f"❌ Error moving expired jobs: {e}")
        return 0


@app.post("/api/admin/manage-job-status")
async def manage_job_status(current_user: dict = Depends(get_current_user)):
    """
    Move expired jobs to ongoing. Requires a logged-in organization user.
    (Also runs automatically every few minutes in the background.)
    """
    if current_user.get("user_type") != "organization":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only organizations can access this endpoint")
    try:
        moved_count = await move_expired_jobs_to_ongoing()
        return {
            "success": True,
            "message": f"Moved {moved_count} jobs to ongoing status"
        }
    except Exception as e:
        print(f"❌ Error in manage job status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.put("/api/organization-jobpost/{job_id}/apply")
async def apply_for_job(
    job_id: str,
    application_data: Dict[str, Any] = Body(...),
    current_user: dict = Depends(get_current_user)
):
    """
    Apply for a job posting (add candidate to applied_candidates array)
    """
    try:
        # Verify user is a candidate (regular user)
        if current_user.get("user_type") != "user":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only candidates can apply for jobs"
            )

        # Check if user has already applied (job-applied is source of truth)
        applied_exists = await job_applied_collection.find_one({
            "job_id": job_id,
            "email": current_user["email"]
        })
        if applied_exists:
            print(f"⚠️ [APPLY] Already registered: {current_user['email']} for job {job_id}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Already registered"
            )

        # Get job details (must exist in open jobs to apply)
        job_details = await open_jobs_collection.find_one({"job_id": job_id})
        if not job_details:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found"
            )

        if job_details.get("applications_paused"):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=APPLICATIONS_PAUSED_MESSAGE)
        # Enforce applicant intake limit (if configured) before heavy processing
        applicant_limit = job_details.get("applicant_limit")
        if isinstance(applicant_limit, int) and applicant_limit > 0:
            current_count = len(job_details.get("applied_candidates") or [])
            if current_count >= applicant_limit:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Applicant intake limit reached for this job. Please wait until the company increases the limit or contact the HR team."
                )

        # Get user profile for resume URL
        user_profile = await user_data_collection.find_one({"user_email": current_user["email"]})
        resume_url = application_data.get("resume_url", "")
        if not resume_url and user_profile:
            resume_url = user_profile.get("resumeUrl", "") or user_profile.get("resume_url", "")
        print(f"📄 [APPLY] Resume URL for {current_user['email']}: {resume_url}")

        user_additional_details = (application_data.get("additional_details") or "").strip()
        if not resume_url:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Resume not found. Please upload your resume in your profile before applying."
            )

        # Require phone number from user profile (not from resume)
        profile_phone = (user_profile or {}).get("phone") or ""
        if not profile_phone or str(profile_phone).strip() == "":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please add your phone number in your profile before applying."
            )

        # Get resume bytes from S3 only (no local storage)
        resume_bytes = None
        if is_s3_url(resume_url):
            resume_bytes = download_from_s3_url(resume_url)
        if not resume_bytes:
            print(f"⚠️ [APPLY] Resume file not found: url={resume_url}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your resume file could not be found. Please re-upload your resume in your profile so we can run the evaluation."
            )

        # Parse resume with OpenAI and save to user profile (support PDF/DOCX via RAG)
        parser = ResumeParser()
        try:
            resume_text = ""
            try:
                from services.rag import extract_text_from_file
                resume_text = extract_text_from_file(resume_bytes, "resume.pdf")
                if resume_text and resume_text.startswith("Error:"):
                    resume_text = ""
            except ImportError:
                pass
            if not resume_text or len(resume_text.strip()) < 10:
                resume_text = parser.extract_text_from_pdf(resume_bytes)
            if not resume_text or len(resume_text.strip()) < 10:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Could not extract text from your resume. Please ensure the PDF contains readable text."
                )
            parsed_resume_data = await asyncio.to_thread(parser.parse, resume_text)
        except ValueError as e:
            print(f"❌ [APPLY] Resume parse error: {e}")
            msg = str(e)
            from services.ai_health import is_ai_unavailable
            if is_ai_unavailable(msg) and _allow_apply_without_ai():
                parsed_resume_data = {}
            elif is_ai_unavailable(msg):
                # Our AI service is down/busy - don't blame the candidate's resume
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=AI_BUSY_MESSAGE
                )
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Could not parse your resume. Please ensure the PDF contains readable text."
                )
        except HTTPException:
            raise
        except Exception as e:
            print(f"❌ [APPLY] Resume parse error: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your resume could not be processed. Please re-upload a valid PDF."
            )

        if parsed_resume_data:  # never overwrite a saved profile with an empty result
            await user_data_collection.update_one(
                {"user_email": current_user["email"]},
                {"$set": {"parsed_resume_data": parsed_resume_data, "updated_at": datetime.utcnow()}},
                upsert=True
            )

        # AI evaluation (same helper as Quick Apply / HR add): text report + structured scores
        try:
            ai_evaluation, ai_assessment = await _ai_assessment(job_details, parsed_resume_data, user_additional_details, resume_text=resume_text)
        except IntakeError:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=AI_BUSY_MESSAGE)

        combined_details = (user_additional_details + "\n\n--- AI Evaluation ---\n" + ai_evaluation).strip() if user_additional_details else ai_evaluation

        candidate_data = {
            "name": application_data.get("name", current_user.get("name", "")),
            "email": current_user["email"],
            "resume_url": resume_url,
            "additional_details": combined_details or ""
        }
        
        # Add candidate to applied_candidates array in open-jobs collection
        result = await open_jobs_collection.update_one(
            {"job_id": job_id},
            {"$push": {"applied_candidates": candidate_data}}
        )

        if result.modified_count == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found or already closed"
            )

        # Also save to job-applied collection for user's tracking
        applied_job_data = {
            "job_id": job_id,
            "name": candidate_data["name"],
            "email": current_user["email"],
            "resume_url": resume_url,
            "status": "applied",
            "additional_details": combined_details,
            "ai_assessment": ai_assessment,
            "applied_at": datetime.utcnow()
        }

        await job_applied_collection.insert_one(applied_job_data)

        print(f"✅ [PUT /api/organization-jobpost/{job_id}/apply] Application submitted by: {current_user['email']}")

        return {
            "success": True,
            "message": "Job applied"
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error applying for job: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error applying for job: {str(e)}"
        )


# =====================================================================================
# Application intake without a candidate account: Quick Apply + HR bulk add
# =====================================================================================
import re
import secrets as _secrets
import time as _time
from collections import defaultdict as _defaultdict
from fastapi import Request as _Request

_RESUME_EXTS = {".pdf": "application/pdf",
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
MAX_RESUME_BYTES = 10 * 1024 * 1024
MAX_BULK_FILES = 50
BULK_SOURCES = {"linkedin": "LinkedIn", "naukri": "Naukri", "indeed": "Indeed", "referral": "Referral",
                "email": "Email", "walk_in": "Walk-in", "other": "Other"}
_PLACEHOLDER = "info not available in resume"


class IntakeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _resume_ext(filename: str, data: bytes) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in _RESUME_EXTS:
        if data[:4] == b"%PDF":
            return ".pdf"
        raise IntakeError("bad_type", "Only PDF or DOCX resumes are supported")
    return ext


async def _resume_text(data: bytes, filename: str) -> str:
    from services.rag import extract_text_from_file
    ext = _resume_ext(filename, data)
    text = await asyncio.to_thread(extract_text_from_file, data, "resume" + ext)
    if not text or text.startswith("Error") or len(text.strip()) < 30:
        raise IntakeError("no_text", "Resume has no readable text (it may be a scanned image)")
    return text


AI_BUSY_MESSAGE = "Our system is busy right now. Please try again after some time."
APPLICATIONS_PAUSED_MESSAGE = ("Applications for this role are paused at the moment. The hiring team is reviewing the candidates who have already applied. Please check back later.")
NO_AI_NOTE = "AI screening not available: the AI service could not be reached when this application was received."


def _allow_apply_without_ai() -> bool:
    """LOCAL TESTING ONLY: accept applications without AI screening (no score is made up).
    Needs ALLOW_APPLY_WITHOUT_AI=1 AND local test mode, so it can never switch on in production."""
    from services.test_mode import email_dry_run, safe_test_mode
    return os.getenv("ALLOW_APPLY_WITHOUT_AI", "").strip() == "1" and (email_dry_run() or safe_test_mode())


async def _parse_resume_safe(text: str) -> dict:
    """AI resume parsing. If the AI service itself is down (no credits / key / outage) the application
    is NOT accepted half-done: the caller gets IntakeError('ai_unavailable') and the admin is alerted."""
    from services.ai_health import is_ai_unavailable
    try:
        return await asyncio.to_thread(ResumeParser().parse, text)
    except Exception as e:
        if is_ai_unavailable(e):
            print(f"[intake] AI unavailable: {str(e)[:200]}")
            if _allow_apply_without_ai():
                return {}
            raise IntakeError("ai_unavailable", AI_BUSY_MESSAGE)
        print(f"[intake] resume parse failed (continuing): {e}")
        return {}


def _structured_assessment(result: dict) -> dict:
    """Clean, typed copy of the AI assessment for storage (scores always ints 0-100 or None)."""
    def score(v):
        try:
            return max(0, min(100, int(round(float(v)))))
        except (TypeError, ValueError):
            return None
    jd = result.get("jd_analysis") or {}
    cf = result.get("cultural_fit") or {}
    ok = "error" not in jd and jd.get("jd_relevance_score") is not None
    return {
        "jd_match": {
            "available": ok,
            "score": score(jd.get("jd_relevance_score")) if ok else None,
            "recommendation": jd.get("recommendation") if ok else None,
            "sub_scores": {k: score(v) for k, v in (jd.get("sub_scores") or {}).items()} if ok else {},
            "matched_skills": list(jd.get("matched_skills") or []) if ok else [],
            "missing_skills": list(jd.get("missing_skills") or []) if ok else [],
            "missing_must_have": list(jd.get("missing_must_have") or []) if ok else [],
            "partial_skills": list(jd.get("partial_skills") or []) if ok else [],
            "requirements": list(jd.get("requirements") or []) if ok else [],
            "candidate_years_experience": jd.get("candidate_years_experience") if ok else None,
            "strengths": list(jd.get("strengths") or []) if ok else [],
            "gaps": list(jd.get("gaps") or []) if ok else [],
            "summary": jd.get("summary") if ok else None,
        },
        "cultural_fit": {
            "score": score(cf.get("score")) if cf.get("score") is not None else None,
            "recommendation": cf.get("recommendation"),
            "breakdown": cf.get("breakdown") or {},
            "employees_compared": cf.get("employee_count", 0),
        },
        "evaluated_at": datetime.utcnow(),
    }


async def _ai_assessment(job: dict, parsed: dict, additional_details: str, resume_text: str = ""):
    """
    Same comparator evaluation for every apply path. Returns (report_text, structured_assessment).
    If the AI service is down while scoring, raises IntakeError('ai_unavailable') so nothing is saved half-done.
    """
    from services.ai_health import is_ai_unavailable
    if not parsed:
        return (NO_AI_NOTE if _allow_apply_without_ai() else ""), None
    jd_text = await asyncio.to_thread(_read_text_from_static_file_or_s3, static_dir, job.get("file_path", "")) or ""
    if not jd_text:
        jd_text = (f"Job Role: {job.get('role', 'Info not given')}\n"
                   f"Company: {(job.get('company') or {}).get('name', 'Info not given')}\n"
                   f"Location: {job.get('location', 'Info not given')}\nWork mode: {work_mode_label(job) or 'Info not given'}\nNotes: {job.get('notes', '')}")
    org_email = (job.get("company") or {}).get("email")
    org_data = await organization_data_collection.find_one({"email": org_email}) if org_email else None
    employees_data = await asyncio.to_thread(_build_employees_data_from_org, static_dir, org_data)
    info = {"additional_details": additional_details} if additional_details else {}
    try:
        comparator = ComparatorAgent(employees_data=employees_data)
        _scored = dict(parsed)
        if resume_text and resume_text.strip():
            _scored["_resume_text"] = resume_text.strip()[:12000]  # original wording = best evidence
        result = await asyncio.to_thread(comparator.process_structured, candidate_data=_scored,
                                         job_description=jd_text, additional_info=info)
    except Exception as e:
        if is_ai_unavailable(e):
            if _allow_apply_without_ai():
                return NO_AI_NOTE, None
            raise IntakeError("ai_unavailable", AI_BUSY_MESSAGE)
        print(f"[assessment] failed (continuing without AI summary): {e}")
        return "", None
    jd_err = (result.get("jd_analysis") or {}).get("error")
    if jd_err and is_ai_unavailable(jd_err):
        if _allow_apply_without_ai():
            return NO_AI_NOTE, None
        raise IntakeError("ai_unavailable", AI_BUSY_MESSAGE)
    return result.get("report_text") or "", _structured_assessment(result)


async def _job_for_intake(job_id: str, allow_ongoing: bool):
    job = await open_jobs_collection.find_one({"job_id": job_id})
    if job:
        return job, open_jobs_collection
    if allow_ongoing:
        job = await ongoing_jobs_collection.find_one({"job_id": job_id})
        if job:
            return job, ongoing_jobs_collection
    return None, None


async def _intake_application(*, job_id: str, allow_ongoing: bool, name: str, email: str, phone: str,
                              resume_bytes: bytes, filename: str, source: str, resume_text: str,
                              parsed: Optional[dict] = None, additional_details: str = "",
                              added_by: Optional[str] = None) -> dict:
    """Create an application exactly like the normal apply flow (score + AI evaluation)."""
    email = email.strip().lower()
    if await job_applied_collection.find_one({"job_id": job_id, "email": email}, {"_id": 1}):
        raise IntakeError("duplicate", "Already applied for this job")
    job, coll = await _job_for_intake(job_id, allow_ongoing)
    if not job:
        raise IntakeError("job_closed", "This job is not accepting applications")
    if job.get("applications_paused") and source == "quick_apply":
        raise IntakeError("paused", APPLICATIONS_PAUSED_MESSAGE)
    limit = job.get("applicant_limit")
    if isinstance(limit, int) and limit > 0 and len(job.get("applied_candidates") or []) >= limit:
        raise IntakeError("limit", "Applicant limit reached for this job (increase the limit in Job Posting)")

    ext = _resume_ext(filename, resume_bytes)
    try:
        resume_url = await asyncio.to_thread(upload_bytes_to_s3, resume_bytes, "uploads", ext, _RESUME_EXTS[ext])
    except Exception as e:
        print(f"[intake] resume upload failed: {e}")
        raise IntakeError("storage", "Could not store the resume file. Please try again.")

    if parsed is None:
        parsed = await _parse_resume_safe(resume_text)
    ai_evaluation, assessment = await _ai_assessment(job, parsed, additional_details, resume_text=resume_text)
    combined = (additional_details + "\n\n--- AI Evaluation ---\n" + ai_evaluation).strip() if additional_details else ai_evaluation

    async with _intake_lock:
        return await _intake_commit(job_id=job_id, allow_ongoing=allow_ongoing, name=name, email=email, phone=phone,
                                    resume_url=resume_url, combined=combined, source=source, parsed=parsed,
                                    added_by=added_by, assessment=assessment)


_intake_lock = asyncio.Lock()


async def _intake_commit(*, job_id, allow_ongoing, name, email, phone, resume_url, combined, source, parsed, added_by,
                         assessment=None):
    """Duplicate/limit re-check + write, serialized so two copies of one person can never both be added."""
    if await job_applied_collection.find_one({"job_id": job_id, "email": email}, {"_id": 1}):
        raise IntakeError("duplicate", "Already applied for this job")
    job, coll = await _job_for_intake(job_id, allow_ongoing)
    if not job:
        raise IntakeError("job_closed", "This job is not accepting applications")
    if job.get("applications_paused") and source == "quick_apply":
        raise IntakeError("paused", APPLICATIONS_PAUSED_MESSAGE)
    limit = job.get("applicant_limit")
    if isinstance(limit, int) and limit > 0 and len(job.get("applied_candidates") or []) >= limit:
        raise IntakeError("limit", "Applicant limit reached for this job (increase the limit in Job Posting)")
    now = datetime.utcnow()
    track_token = _secrets.token_urlsafe(18)
    candidate_entry = {"name": name, "email": email, "resume_url": resume_url,
                       "additional_details": combined or "", "source": source}
    res = await coll.update_one({"job_id": job_id}, {"$push": {"applied_candidates": candidate_entry}})
    if res.modified_count == 0:
        raise IntakeError("job_closed", "This job is not accepting applications")
    doc = {
        "job_id": job_id, "name": name, "email": email, "phone": phone or "", "resume_url": resume_url,
        "status": "applied", "additional_details": combined or "", "applied_at": now,
        "source": source, "track_token": track_token, "parsed_resume_data": parsed or {},
        "ai_assessment": assessment,
    }
    if added_by:
        doc["added_by"] = added_by
    try:
        await job_applied_collection.insert_one(doc)
    except Exception:
        await coll.update_one({"job_id": job_id}, {"$pull": {"applied_candidates": {"email": email, "source": source}}})
        raise
    return doc


def _client_ip(request: _Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    # rightmost entry is the one added by our own proxy (nginx); earlier entries can be faked
    return (fwd.split(",")[-1].strip() if fwd else (request.client.host if request.client else "")) or "unknown"


_quick_apply_hits = _defaultdict(list)
QUICK_APPLY_PER_HOUR = int(os.getenv("QUICK_APPLY_PER_HOUR", "10"))


def _rate_limited(ip: str) -> bool:
    now = _time.time()
    hits = [t for t in _quick_apply_hits[ip] if now - t < 3600]
    _quick_apply_hits[ip] = hits
    if len(hits) >= QUICK_APPLY_PER_HOUR:
        return True
    hits.append(now)
    return False


@app.post("/api/public/jobs/{job_id}/quick-apply")
async def quick_apply(
    job_id: str,
    request: _Request,
    name: str = Form(...),
    email: str = Form(...),
    phone: str = Form(...),
    additional_details: str = Form(""),
    resume: UploadFile = File(...),
):
    """Apply without an account: name, email, phone and resume."""
    from services.contact_extract import is_valid_email, _normalize_phone
    name = " ".join((name or "").split())[:80]
    email_n = (email or "").strip().lower()
    if len(name) < 2:
        raise HTTPException(status_code=400, detail="Please enter your full name")
    if not is_valid_email(email_n):
        raise HTTPException(status_code=400, detail="Please enter a valid email address")
    digits = re.sub(r"\D", "", phone or "")
    phone_n = _normalize_phone(phone or "") or (("+" + digits) if 8 <= len(digits) <= 15 else None)
    if not phone_n:
        raise HTTPException(status_code=400, detail="Please enter a valid phone number")
    if _rate_limited(_client_ip(request)):
        raise HTTPException(status_code=429, detail="Too many applications from this network. Please try again later.")

    data = await resume.read()
    if not data:
        raise HTTPException(status_code=400, detail="Please attach your resume")
    if len(data) > MAX_RESUME_BYTES:
        raise HTTPException(status_code=413, detail="Resume is too large (max 10 MB)")
    try:
        text = await _resume_text(data, resume.filename or "")
        doc = await _intake_application(
            job_id=job_id, allow_ongoing=False, name=name, email=email_n, phone=phone_n,
            resume_bytes=data, filename=resume.filename or "", source="quick_apply", resume_text=text,
            additional_details=(additional_details or "").strip()[:2000],
        )
    except IntakeError as e:
        code = {"duplicate": 409, "job_closed": 404, "limit": 400, "ai_unavailable": 503, "paused": 409}.get(e.code, 400)
        detail = ("You have already applied for this job with this email." if e.code == "duplicate" else e.message)
        if e.code == "limit":
            detail = "Applicant intake limit reached for this job. Please contact the HR team."
        raise HTTPException(status_code=code, detail=detail)

    track_url = _track_url(doc["track_token"])
    await _notify_candidate_for_job(job_id, email_n, "application_received", name=name)
    return {"success": True, "message": "Application submitted", "track_url": track_url}


@app.get("/api/public/applications/{track_token}")
async def track_application(track_token: str):
    """Candidate status page without login (secret link from the candidate's emails)."""
    if not track_token or len(track_token) < 16:
        raise HTTPException(status_code=404, detail="Application not found")
    applied = await job_applied_collection.find_one({"track_token": track_token})
    if not applied:
        raise HTTPException(status_code=404, detail="Application not found")
    job = await _find_job_any_state(applied["job_id"]) or {}
    invites = await _candidate_invites(applied["job_id"], applied["email"])
    return {
        "success": True,
        "application": {
            "name": applied.get("name", ""),
            "job_id": applied["job_id"],
            "role": job.get("role", ""),
            "company": {"name": (job.get("company") or {}).get("name", "")},
            "location": job.get("location", ""),
            "job_type": job.get("job_type", ""),
            "work_mode": job.get("work_mode"),
            "office_days": job.get("office_days"),
            "status": applied.get("status", "applied"),
            "applied_at": applied.get("applied_at"),
            "rounds": _candidate_round_timeline(applied, invites, await _candidate_offers(applied["job_id"], applied["email"])),
        },
    }


# ------------------------------- HR bulk add ----------------------------------------

bulk_imports_collection = db["bulk_imports"]


def _clean_parsed_name(parsed: dict, text: str = "") -> str:
    """AI-read name, accepted only if it really appears in the resume (no invented names)."""
    n = " ".join(str((parsed or {}).get("Name") or "").split())
    if not n or n.lower() == _PLACEHOLDER or "@" in n or len(n) > 80:
        return ""
    squash = lambda x: re.sub(r"[^a-z]", "", x.lower())
    if text and squash(n) not in squash(text):
        return ""
    return n


async def _bulk_process_one(batch_id: str, idx: int, filename: str, data: bytes, job_id: str,
                            source: str, added_by: str) -> None:
    from services.contact_extract import extract_contacts, guess_name
    result = {"file": filename, "status": "failed", "reason": "", "name": "", "email": "", "phone": ""}
    try:
        text = await _resume_text(data, filename)
        parsed = await _parse_resume_safe(text)
        ai_email = parsed.get("Email") if isinstance(parsed.get("Email"), str) else ""
        ai_phone = parsed.get("Number") if isinstance(parsed.get("Number"), str) else ""
        contacts = await asyncio.to_thread(extract_contacts, text, data, filename, ai_email, ai_phone)
        if not contacts["email"]:
            raise IntakeError("no_email", "No email address found in the resume")
        name = _clean_parsed_name(parsed, text) or guess_name(text, contacts["email"]) or contacts["email"].split("@")[0]
        result.update(name=name, email=contacts["email"], phone=contacts.get("phone") or "")
        await _intake_application(
            job_id=job_id, allow_ongoing=True, name=name, email=contacts["email"], phone=contacts.get("phone") or "",
            resume_bytes=data, filename=filename, source=source, resume_text=text, parsed=parsed, added_by=added_by,
        )
        result["status"] = "added"
        if contacts.get("email_source") == "resume_text_uncertain":
            result["reason"] = "Added - email looked unusual in the resume, please double-check"
    except IntakeError as e:
        result["status"] = "skipped" if e.code == "duplicate" else "failed"
        result["reason"] = ("AI is not available right now (OpenAI credits/key). Please upload this resume again later."
                            if e.code == "ai_unavailable" else e.message)
    except Exception as e:
        print(f"[bulk] {filename}: {e}")
        result["reason"] = "Could not process this file"
    await bulk_imports_collection.update_one(
        {"batch_id": batch_id},
        {"$set": {f"results.{idx}": result, "updated_at": datetime.utcnow()}, "$inc": {"done": 1}},
    )


async def _bulk_process(batch_id: str, items: list, job_id: str, source: str, added_by: str) -> None:
    sem = asyncio.Semaphore(3)

    async def run(idx, fname, data):
        async with sem:
            await _bulk_process_one(batch_id, idx, fname, data, job_id, source, added_by)

    await asyncio.gather(*(run(i, f, d) for i, f, d in items))
    await bulk_imports_collection.update_one(
        {"batch_id": batch_id}, {"$set": {"status": "completed", "completed_at": datetime.utcnow()}})


@app.post("/api/organization-jobpost/{job_id}/bulk-add")
async def bulk_add_candidates(
    job_id: str,
    files: List[UploadFile] = File(...),
    source: str = Form("other"),
    current_user: dict = Depends(get_current_user),
):
    """HR drops resumes collected elsewhere; each one is read, scored and added to the job's flow."""
    job = await _require_org_job(job_id, current_user)
    if await closed_jobs_collection.find_one({"job_id": job_id}, {"_id": 1}):
        raise HTTPException(status_code=400, detail="This job is closed. Reopen it to add candidates.")
    if not files:
        raise HTTPException(status_code=400, detail="Please add at least one resume")
    if len(files) > MAX_BULK_FILES:
        raise HTTPException(status_code=400, detail=f"Please upload at most {MAX_BULK_FILES} resumes at a time")
    source = source if source in BULK_SOURCES else "other"

    batch_id = str(uuid.uuid4())
    results, items = [], []
    for f in files:
        data = await f.read()
        fname = (f.filename or "resume")[:200]
        r = {"file": fname, "status": "pending", "reason": "", "name": "", "email": "", "phone": ""}
        ext = os.path.splitext(fname)[1].lower()
        if not data:
            r.update(status="failed", reason="Empty file")
        elif len(data) > MAX_RESUME_BYTES:
            r.update(status="failed", reason="File is larger than 10 MB")
        elif ext not in _RESUME_EXTS and data[:4] != b"%PDF":
            r.update(status="failed", reason="Only PDF or DOCX resumes are supported")
        else:
            items.append((len(results), fname, data))
        results.append(r)

    await bulk_imports_collection.insert_one({
        "batch_id": batch_id, "job_id": job_id, "org_email": get_org_email(current_user),
        "created_by": current_user.get("email"), "source": source, "status": "processing" if items else "completed",
        "total": len(results), "done": len(results) - len(items), "results": results, "created_at": datetime.utcnow(),
    })
    if items:
        asyncio.create_task(_bulk_process(batch_id, items, job_id, source, current_user.get("email", "")))
    return {"success": True, "batch_id": batch_id, "total": len(results), "queued": len(items)}


@app.get("/api/organization-jobpost/{job_id}/bulk-add/{batch_id}")
async def bulk_add_status(job_id: str, batch_id: str, current_user: dict = Depends(get_current_user)):
    await _require_org_job(job_id, current_user)
    batch = await bulk_imports_collection.find_one({"batch_id": batch_id, "job_id": job_id}, {"_id": 0})
    if not batch:
        raise HTTPException(status_code=404, detail="Upload not found")
    counts = {k: sum(1 for r in batch["results"] if r["status"] == k) for k in ("added", "skipped", "failed", "pending")}
    return {"success": True, "status": batch["status"], "total": batch["total"], "done": batch["done"],
            "counts": counts, "results": batch["results"]}



@app.get("/api/jobs")
async def get_all_open_jobs(current_user: dict = Depends(get_current_user)):
    """
    Get all open job postings for candidates to view (Protected - users only)
    """
    try:
        # Verify user is a candidate (regular user)
        if current_user.get("user_type") != "user":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only candidates can view job listings"
            )

        # Expired jobs are moved to ongoing by a background task (see _job_status_scheduler)

        # Get all open jobs
        jobs_cursor = open_jobs_collection.find({}).sort("created_at", -1)

        jobs = []
        async for job in jobs_cursor:
            # Convert ObjectId to string
            job["_id"] = str(job["_id"])
            # Privacy: never send other applicants' details to candidates
            others = job.pop("applied_candidates", None) or []
            job["applicant_count"] = len(others)
            job["applied_candidates"] = [{"email": c.get("email")} for c in others if c.get("email") == current_user.get("email")]
            jobs.append(job)

        return {
            "success": True,
            "jobs": jobs
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching jobs for candidates: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


async def _candidate_invites(job_id: str, email: str) -> list:
    """Interview invites for the candidate timeline, without rounds that already have feedback."""
    invites = []
    async for inv in interview_webhook_collection.find(
        {"job_id": job_id, "applicantEmail": email},
        {"_id": 0, "webhook_id": 1, "round": 1, "status": 1, "is_ai_interview": 1, "location_type": 1, "selected_date": 1,
         "selected_time": 1, "meeting_link": 1, "location": 1, "interview_link": 1, "created_at": 1},
    ).sort("created_at", 1):
        invites.append(inv)
    ids = [i.get("webhook_id") for i in invites if i.get("status") == "submitted" and i.get("webhook_id")]
    if ids:
        done = set()
        async for fb in interview_feedback_collection.find({"webhook_id": {"$in": ids}, "status": "submitted"}, {"webhook_id": 1}):
            done.add(fb["webhook_id"])
        invites = [i for i in invites if i.get("webhook_id") not in done]
    return invites


_CANDIDATE_HIDDEN_JOB_FIELDS = ("applied_candidates", "ai_interview_settings", "created_by", "linkedin_post", "salesforce")


def _candidate_safe_details(text: str) -> str:
    """Candidates see their own submitted details, never the internal AI evaluation."""
    return (text or "").split("--- AI Evaluation ---")[0].strip()


def _real_meet_link(link) -> str:
    """A joinable meeting URL, or '' for empty values and placeholders (e.g. meet.google.com/new)."""
    link = (link or "").strip() if isinstance(link, str) else ""
    if not link.startswith("https://"):
        return ""
    if re.match(r"^https://meet\.google\.com/(new|lookup/?.*)?/?$", link):
        return ""
    return link


async def _candidate_offers(job_id: str, email: str) -> list:
    """Offers for the candidate timeline (newest last); replaced offers are left out."""
    out = []
    async for o in offer_webhook_collection.find(
            {"job_id": job_id, "applicantEmail": email, "status": {"$ne": "superseded"}},
            {"_id": 0, "status": 1, "created_at": 1, "responded_at": 1}).sort("created_at", 1):
        out.append(o)
    return out


def _ist_text(value) -> str:
    """'02 Dec 2026, 05:30 PM' in India time for a stored UTC datetime."""
    if not isinstance(value, datetime):
        return ""
    return (value + timedelta(hours=5, minutes=30)).strftime("%d %b %Y, %I:%M %p")


def _decision_steps(applied: dict, offers: list) -> list:
    """Steps after the interview rounds: HR decision (after a final round), offer sent, offer response."""
    steps = []
    status = (applied.get("status") or "").lower()
    had_final = any((pr.get("interview_outcome") or "").lower() == "final_review"
                    for pr in applied.get("previous_rounds") or [])
    if had_final or status in ("hr_decision_pending", "on_hold", "selected", "offer_sent", "offer_accepted"):
        decided_at = _ist_text(applied.get("updated_at")) if status not in ("hr_decision_pending",) else ""
        if status == "hr_decision_pending":
            steps.append({"round": "Final decision", "mode": "Hiring team", "date": "", "time": "",
                          "status": "invited", "result": "Waiting for the hiring team's decision"})
        elif status == "on_hold":
            steps.append({"round": "Final decision", "mode": "Hiring team", "date": decided_at, "time": "",
                          "status": "invited", "result": "On hold"})
        elif status in ("selected", "offer_sent", "offer_accepted"):
            steps.append({"round": "Final decision", "mode": "Hiring team", "date": "" if offers else decided_at,
                          "time": "", "status": "completed", "result": "Selected"})
        elif status == "rejected" and had_final:
            steps.append({"round": "Final decision", "mode": "Hiring team", "date": decided_at, "time": "",
                          "status": "completed", "result": "Not selected"})
    if offers:
        last = offers[-1]
        steps.append({"round": "Offer letter", "mode": "Offer", "date": _ist_text(last.get("created_at")), "time": "",
                      "status": "completed", "result": "Offer sent - check your email"})
        resp = (last.get("status") or "").lower()
        if resp == "accepted":
            steps.append({"round": "Offer response", "mode": "Offer", "date": _ist_text(last.get("responded_at")), "time": "",
                          "status": "completed", "result": "Offer accepted"})
        elif resp == "rejected":
            steps.append({"round": "Offer response", "mode": "Offer", "date": _ist_text(last.get("responded_at")), "time": "",
                          "status": "completed", "result": "Offer declined"})
        else:
            steps.append({"round": "Offer response", "mode": "Offer", "date": "", "time": "",
                          "status": "invited", "result": "Waiting for your response"})
    return steps


def _candidate_round_timeline(applied: dict, invites: list, offers: list = None) -> list:
    """Round history for the candidate: what happened and when. No scores, comments or interviewer feedback."""
    rounds = []
    for pr in applied.get("previous_rounds") or []:
        is_ai = pr.get("type") == "ai_interview"
        outcome = (pr.get("interview_outcome") or "").lower()
        attended = (pr.get("candidate_attended") or "").lower()
        if is_ai:
            result = "Completed - under review"
        elif attended == "no":
            result = "Did not attend"
        elif outcome == "reschedule":
            result = "Rescheduled"
        elif outcome == "proceed":
            result = "Cleared"
        elif outcome == "selected":
            result = "Selected"
        elif outcome == "rejected":
            result = "Not selected"
        elif outcome == "final_review":
            result = "Completed"  # HR's decision is shown as its own step below
        else:
            result = "Completed"
        rounds.append({
            "round": pr.get("round") or "Interview round",
            "mode": "AI interview" if is_ai else "Interview",
            "date": pr.get("interview_date") or "",
            "time": pr.get("interview_time") or "",
            "status": "completed",
            "result": result,
        })
    # Scheduled rounds: ONLY from the application's ongoing_rounds. This is the record the real booking
    # step writes (candidate picked a slot -> interviewer + meeting link assigned) and exactly what the
    # company sees, so both sides always show the same thing.
    for og in applied.get("ongoing_rounds") or []:
        if (og.get("status") or "scheduled") != "scheduled":
            continue
        loc_type = og.get("location_type") or "online"
        entry = {
            "round": og.get("round") or "Interview round",
            "mode": "Offline interview" if loc_type == "offline" else "Online interview",
            "date": og.get("interview_date") or "",
            "time": og.get("interview_time") or "",
            "status": "scheduled",
            "result": "Upcoming",
        }
        link = _real_meet_link(og.get("meeting_link"))
        if link:
            entry["meeting_link"] = link  # offline rounds: backup / virtual option, same as in the email
        if loc_type == "offline" and og.get("location"):
            entry["location"] = og.get("location")
        rounds.append(entry)

    # Invitations the candidate still has to act on (pick a time / take the AI interview).
    # Booked ("submitted") invites are already covered by ongoing_rounds above; nothing is shown
    # once the candidate is out of the process.
    if (applied.get("status") or "") in _CLOSED_CANDIDATE_STATUSES:
        rounds.extend(_decision_steps(applied, offers or []))
        return rounds
    for inv in invites:
        st = inv.get("status")
        if st in ("cancelled", "completed", "submitted", "superseded"):
            continue
        is_ai = bool(inv.get("is_ai_interview"))
        entry = {
            "round": inv.get("round") or "Interview round",
            "mode": "AI interview" if is_ai else ("Offline interview" if inv.get("location_type") == "offline" else "Online interview"),
            "date": "",
            "time": "",
            "status": "invited",
            "result": "Waiting for you to take the AI interview" if is_ai else "Waiting for you to pick a time",
        }
        if is_ai and inv.get("interview_link"):
            entry["interview_link"] = inv.get("interview_link")
        rounds.append(entry)
    rounds.extend(_decision_steps(applied, offers or []))
    return rounds


@app.get("/api/jobs/applied")
async def get_user_applied_jobs(current_user: dict = Depends(get_current_user)):
    """
    Get user's applied jobs with full job details (Protected - users only)
    """
    try:
        # Verify user is a candidate (regular user)
        if current_user.get("user_type") != "user":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only candidates can view applied jobs"
            )

        # Get user's applied jobs from job-applied collection
        applied_cursor = job_applied_collection.find({
            "email": current_user["email"]
        }).sort("applied_at", -1)

        applied_jobs = []
        async for applied_job in applied_cursor:
            job_id = applied_job["job_id"]
            job_details = None
            
            # IMPORTANT: Check all three collections (open, ongoing, closed) for job details
            # This ensures applied jobs are shown regardless of current job status
            collections = [
                ("open", open_jobs_collection),
                ("ongoing", ongoing_jobs_collection),
                ("closed", closed_jobs_collection)
            ]
            
            for collection_name, collection in collections:
                job_details = await collection.find_one({"job_id": job_id})
                if job_details:
                    job_details["job_status"] = collection_name
                    break

            invites = await _candidate_invites(job_id, current_user["email"])
            rounds = _candidate_round_timeline(applied_job, invites, await _candidate_offers(job_id, current_user["email"]))

            if job_details:
                # Convert ObjectId to string
                job_details["_id"] = str(job_details["_id"])
                for _f in _CANDIDATE_HIDDEN_JOB_FIELDS:
                    job_details.pop(_f, None)

                # Combine applied job data with full job details
                combined_job = {
                    **job_details,
                    "application_status": applied_job.get("status", "applied"),
                    "applied_at": applied_job.get("applied_at"),
                    "updated_at": applied_job.get("updated_at"),
                    "additional_details": _candidate_safe_details(applied_job.get("additional_details", "")),
                    "rounds": rounds,
                }
                applied_jobs.append(combined_job)
            else:
                # If job not found in any collection, still include it with basic info
                # This ensures ALL applied jobs are shown regardless of job status or existence
                print(f"⚠️ Job {job_id} not found in any collection, but including in applied jobs")
                basic_job = {
                    "job_id": job_id,
                    "role": "Job details unavailable",
                    "company": {
                        "name": "Unknown",
                        "email": ""
                    },
                    "location": "Info not given",
                    "application_status": applied_job.get("status", "applied"),
                    "applied_at": applied_job.get("applied_at"),
                    "additional_details": _candidate_safe_details(applied_job.get("additional_details", "")),
                    "rounds": rounds,
                    "job_status": "unknown"
                }
                applied_jobs.append(basic_job)
        
        print(f"✅ Returning {len(applied_jobs)} applied jobs for user {current_user['email']}")

        return {
            "success": True,
            "jobs": applied_jobs
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching applied jobs: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.get("/api/jobs/{job_id}/company")
async def get_company_profile_for_job(job_id: str):
    """
    Public company profile shown to candidates (from a job).
    Excludes employees, team members, credits/payments and integrations.
    """
    job = await _find_job_any_state(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    org_email = (job.get("company") or {}).get("email", "")
    org = await organization_data_collection.find_one({"email": org_email}) or {}
    logo_url = ""
    logo_path = org.get("logo_path") or ""
    if logo_path:
        try:
            logo_url = generate_presigned_url(logo_path) if is_s3_url(logo_path) else logo_path
        except Exception:
            logo_url = ""
    open_roles = []
    async for j in open_jobs_collection.find(
        {"company.email": org_email},
        {"_id": 0, "job_id": 1, "role": 1, "location": 1, "job_type": 1, "application_close_date": 1, "work_mode": 1, "office_days": 1},
    ).sort("created_at", -1).limit(20):
        open_roles.append(j)
    return {
        "success": True,
        "company": {
            "name": org.get("name") or (job.get("company") or {}).get("name", ""),
            "logo_url": logo_url or "",
            "industry": org.get("category", ""),
            "company_size": org.get("company_size", ""),
            "founded": org.get("founded", ""),
            "website": org.get("website", ""),
            "email": org.get("email", ""),
            "phone": org.get("number", ""),
            "location": org.get("location", ""),
            "about": org.get("about_company", ""),
            "linkedin_url": org.get("linkedin_link", ""),
            "twitter_url": org.get("instagram_link", ""),
        },
        "open_roles": open_roles,
    }


@app.get("/api/public/jobs/{job_id}")
async def get_public_job(job_id: str):
    """
    Get a single job by ID for public viewing (no auth required).
    Used for shareable job links. Does not return applied_candidates.
    """
    try:
        await move_expired_jobs_to_ongoing()
        job = await open_jobs_collection.find_one({"job_id": job_id})
        if job is not None:
            job["job_status"] = "open"
        else:
            job = await ongoing_jobs_collection.find_one({"job_id": job_id})
            if job is not None:
                job["job_status"] = "ongoing"
            else:
                job = await closed_jobs_collection.find_one({"job_id": job_id})
                if job is not None:
                    job["job_status"] = "closed"
        if not job:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found"
            )
        # Compute applicant intake status without exposing individual applicants
        job = dict(job)
        job["_id"] = str(job["_id"])
        applicant_limit = job.get("applicant_limit")
        applicant_count = len(job.get("applied_candidates") or [])
        job["applicant_limit"] = applicant_limit
        job["applicant_count"] = applicant_count
        job["intake_limit_reached"] = bool(
            isinstance(applicant_limit, int) and applicant_limit > 0 and applicant_count >= applicant_limit
        )
        # Do not expose applicants, AI interview questions or internal fields publicly
        for _f in _CANDIDATE_HIDDEN_JOB_FIELDS:
            job.pop(_f, None)
        return {"success": True, "job": job}
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching public job {job_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.get("/api/jobs/{job_id}")
async def get_single_job(
    job_id: str,
    current_user: dict = Depends(get_current_user)
):
    """
    Get a single job by ID for candidates (Protected - users only).
    Looks in open, then ongoing, then closed so users can view details
    for jobs they applied to or that have moved past open.
    """
    try:
        if current_user.get("user_type") != "user":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only candidates can view job details"
            )
        await move_expired_jobs_to_ongoing()
        job = await open_jobs_collection.find_one({"job_id": job_id})
        if job is not None:
            job["job_status"] = "open"
        else:
            job = await ongoing_jobs_collection.find_one({"job_id": job_id})
            if job is not None:
                job["job_status"] = "ongoing"
            else:
                job = await closed_jobs_collection.find_one({"job_id": job_id})
                if job is not None:
                    job["job_status"] = "closed"
        if not job:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found"
            )
        job["_id"] = str(job["_id"])
        job["applicant_count"] = len(job.get("applied_candidates") or [])
        _lim = job.get("applicant_limit")
        job["intake_limit_reached"] = bool(isinstance(_lim, int) and _lim > 0 and job["applicant_count"] >= _lim)
        for _f in _CANDIDATE_HIDDEN_JOB_FIELDS:
            job.pop(_f, None)
        # Check if current user has already applied (for candidates)
        user_has_applied = False
        applied_doc = await job_applied_collection.find_one({
            "job_id": job_id,
            "email": current_user.get("email")
        })
        if applied_doc:
            user_has_applied = True
        return {"success": True, "job": job, "user_has_applied": user_has_applied}
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching job {job_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ==================== DEMO REQUEST ENDPOINTS ====================

@app.post("/api/demo-request")
async def create_demo_request(request: DemoRequest):
    """
    Handle demo request submission and send email notification
    """
    try:
        # Send email notification
        email_sent = send_demo_request_email(
            name=request.name,
            email=request.email,
            phone=request.phone,
            company_name=request.companyName,
            position=request.position,
            date=request.date,
            time=request.time,
            comments=request.comments or ""
        )
        
        if email_sent:
            return {
                "success": True,
                "message": "Demo request submitted successfully",
                "data": {
                    "name": request.name,
                    "email": request.email,
                    "companyName": request.companyName
                }
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to send email notification"
            )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing demo request: {str(e)}"
        )


# ==================== ORGANIZATION TEAM ENDPOINTS ====================

@app.post("/api/organization-teams")
async def create_or_update_team(
    team_data: Dict[str, Any] = Body(...),
    current_user: dict = Depends(get_current_user)
):
    """
    Create or update organization team data (Protected)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        # Remove _id if it exists
        if "_id" in team_data:
            team_data.pop("_id")

        org_email = get_org_email(current_user)
        
        # Add/update organization email, creator, and timestamp
        team_data["organization_email"] = org_email
        team_data["created_by"] = current_user["email"]  # Track creator
        team_data["updated_at"] = datetime.utcnow()

        # Create or update the teams document for this organization in separate collection
        # Filter by creator for members, by org_email for owner
        if is_org_member(current_user):
            query = {"organization_email": org_email, "created_by": current_user["email"]}
        else:
            query = {"organization_email": org_email}
        
        result = await organization_teams_collection.update_one(
            query,
            {"$set": team_data},
            upsert=True
        )

        print(f"✅ [POST /api/organization-teams] Update result: {result.modified_count} modified, {result.upserted_id} upserted")

        return {
            "success": True,
            "message": "Team data saved successfully"
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error saving team data: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error saving team data: {str(e)}"
        )


@app.get("/api/organization-teams")
async def get_organization_teams(current_user: dict = Depends(get_current_user)):
    """
    Get organization's team data (Protected)
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        org_email = get_org_email(current_user)
        
        # Build query
        if is_org_member(current_user):
            # Members see only their teams
            query = {"organization_email": org_email, "created_by": current_user["email"]}
        else:
            # Owners see all teams
            query = {"organization_email": org_email}
        
        # Get organization teams data from separate collection
        teams_data = await organization_teams_collection.find_one(query)

        if not teams_data:
            # Return empty teams structure if not found
            return {
                "success": True,
                "teams": []
            }

        # Convert ObjectId to string
        teams_data["_id"] = str(teams_data["_id"])

        # Return teams data or empty array
        return {
            "success": True,
            "teams": teams_data.get("teams", [])
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching team data: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ==================== INTERVIEW SCHEDULING ENDPOINTS ====================

class ScheduleInterviewRequest(BaseModel):
    applicantEmail: str
    applicantName: str
    orgEmail: str
    orgName: str
    round: str
    team: str

class FreeSlotsRequest(BaseModel):
    orgEmail: Optional[str] = None   # ignored: taken from the invite
    orgName: Optional[str] = None    # ignored: taken from the invite / company profile
    teamName: Optional[str] = None   # ignored: taken from the invite
    webhook_id: Optional[str] = None  # required: the candidate's scheduling link

@app.post("/api/get-free-slots")
async def get_free_slots(request: FreeSlotsRequest):
    """
    Get free time slots for a team based on team members' calendars
    Public endpoint - no authentication required (for applicant form)
    """
    try:
        # Only a real scheduling link can see free times; company + team always come from that invite
        webhook_record = await interview_webhook_collection.find_one({"webhook_id": request.webhook_id}) if request.webhook_id else None
        if not webhook_record or webhook_record.get("is_ai_interview"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                detail="This scheduling link is not valid. Please use the link from your email.")
        if webhook_record.get("status") in ("cancelled",):
            raise HTTPException(status_code=status.HTTP_410_GONE, detail="This interview link is no longer active.")
        request.orgEmail = webhook_record.get("orgEmail") or ""
        request.teamName = webhook_record.get("team") or ""
        _org_doc = await organization_data_collection.find_one({"email": request.orgEmail}, {"name": 1})
        request.orgName = (_org_doc or {}).get("name") or webhook_record.get("orgName") or ""
        
        # Fetch team data
        teams_data = await organization_teams_collection.find_one({
            "organization_email": request.orgEmail
        })
        
        if not teams_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Interview times can't be shown right now because the interview team isn't set up yet. Please contact the company or try this link again later."
            )
        
        # Find the specific team
        teams = teams_data.get("teams", [])
        target_team = None
        for team in teams:
            if team.get("team_name") == request.teamName:
                target_team = team
                break
        
        if not target_team:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Interview times can't be shown right now because the interview team isn't set up yet. Please contact the company or try this link again later."
            )
        
        # Get calendar links from team members
        members = target_team.get("members", [])
        calendar_links = []
        for member in members:
            calendar_link = member.get("calendar_link", "")
            if calendar_link:
                calendar_links.append(calendar_link)
        
        if not calendar_links:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Interview times can't be shown right now because the interview team isn't set up yet. Please contact the company or try this link again later."
            )
        
        # Get free slots from calendars: the next 30 days (Monday-Friday)
        from services.calendar_service import working_days_in_next
        _cal_stats: Dict[str, int] = {}
        free_slots = get_group_free_slots(calendar_links, days=working_days_in_next(SLOT_SEARCH_CALENDAR_DAYS), stats=_cal_stats)
        
        # Get all booked slots for this organization and team
        # Find all submitted interviews for the same orgEmail and team
        booked_slots = await interview_webhook_collection.find({
            "orgEmail": request.orgEmail,
            "team": request.teamName,
            "status": "submitted",
            "selected_slot_id": {"$exists": True}
        }).to_list(length=1000)
        
        # Create a set of booked slot IDs for quick lookup
        booked_slot_ids = set()
        for booked in booked_slots:
            slot_id = booked.get("selected_slot_id")
            if slot_id:
                booked_slot_ids.add(slot_id)
        
        # Filter out booked slots from free slots
        available_slots = {}
        for date_key, slots_list in free_slots.items():
            available_slots_for_date = [
                slot for slot in slots_list
                if slot.get("slot_id") not in booked_slot_ids
            ]
            # Only add date if there are available slots
            if available_slots_for_date:
                available_slots[date_key] = available_slots_for_date
        
        # If no slots available, send notification email to organization
        no_slots = len(available_slots) == 0
        _all_unreadable = bool(_cal_stats.get("calendars")) and _cal_stats.get("unreadable") == _cal_stats.get("calendars")
        if no_slots and not webhook_record.get("no_slots_notified_at"):
            # tell the company once per scheduling link (not on every page reload)
            await interview_webhook_collection.update_one({"webhook_id": request.webhook_id},
                                                          {"$set": {"no_slots_notified_at": datetime.utcnow()}})
            from services.email_service import send_no_slots_notification_email
            try:
                _job = await _find_job_any_state(webhook_record.get("job_id")) or {}
                await send_no_slots_notification_email(
                    org_email=request.orgEmail,
                    org_name=request.orgName,
                    team_name=request.teamName,
                    days_checked=SLOT_SEARCH_CALENDAR_DAYS,
                    reason="calendar_unreadable" if _all_unreadable else "all_busy",
                    candidate_name=webhook_record.get("applicantName") or "",
                    job_role=_job.get("role") or "",
                    round_name=webhook_record.get("round") or "",
                )
            except Exception as e:
                print(f"⚠️ Error sending no slots notification: {e}")
        
        return {
            "success": True,
            "free_slots": available_slots,
            "no_slots_available": no_slots,
            "days_checked": SLOT_SEARCH_CALENDAR_DAYS,
            # why there are no slots: the interviewers' calendars could not be read, or everyone is busy
            "no_slots_reason": ("calendar_unreadable" if _all_unreadable else "all_busy") if no_slots else None,
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error getting free slots: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting free slots: {str(e)}"
        )


SLOT_SEARCH_CALENDAR_DAYS = int(os.getenv("SLOT_SEARCH_CALENDAR_DAYS", "30") or 30)  # candidates can book up to 30 days ahead


class SendInterviewFormRequest(BaseModel):
    applicantEmail: str
    applicantName: str
    orgEmail: str
    orgName: str
    round: str
    team: str
    job_id: str
    location_type: str  # "online" or "offline"
    is_ai_interview: Optional[bool] = False  # NEW: Flag for AI interview
    ai_interview_settings: Optional[Dict[str, Any]] = None  # questions, duration, difficulty, type, focus
    is_final_round: Optional[bool] = False  # final round: interviewer only reviews, HR decides

@app.post("/api/send-interview-form")
async def send_interview_form(
    request: SendInterviewFormRequest,
    current_user: dict = Depends(get_current_user)
):
    """
    Send interview scheduling form email to applicant
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        # The job must belong to the caller's company and the candidate must have applied to it
        await _require_org_job(request.job_id, current_user)
        if not await job_applied_collection.find_one({"job_id": request.job_id, "email": request.applicantEmail}, {"_id": 1}):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="This candidate has not applied to this job")
        request.orgEmail = get_org_email(current_user)
        _org_doc = await organization_data_collection.find_one({"email": request.orgEmail}, {"name": 1})
        if _org_doc and _org_doc.get("name"):
            request.orgName = _org_doc["name"]  # emails always show the real company name
        
        # Get organization owner (for credits)
        org_email = get_org_email(current_user)
        org_owner = await users_collection.find_one({"email": org_email})
        if not org_owner:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Organization not found"
            )

        # Check if this is an AI interview and enforce AI interview credits
        is_ai_interview = getattr(request, "is_ai_interview", False)
        if is_ai_interview:
            ai_credits = org_owner.get("ai_interview_credits", 0)
            if ai_credits < 1:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Insufficient AI interview credits. Please purchase AI interview credits."
                )
        
        # Get frontend URL from environment (shareable links: AI interview, schedule-interview)
        frontend_url = get_frontend_base_url()
        # Check candidate's current status
        applicant_doc = await job_applied_collection.find_one({
            "job_id": request.job_id,
            "email": request.applicantEmail
        })
        
        candidate_status = applicant_doc.get("status") if applicant_doc else None
        if candidate_status in _CLOSED_CANDIDATE_STATUSES:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="This candidate is no longer in the interview process (rejected or offer stage).")
        
        # If scheduling an AI interview: same job, same person — no two AI interviews
        if is_ai_interview:
            existing_ai = await interview_feedback_collection.find_one({
                "job_id": request.job_id,
                "applicant_email": request.applicantEmail,
                "type": "ai_interview",
                "status": "completed"
            })
            if existing_ai:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="This candidate has already completed an AI interview for this job. Same job, same person — you cannot schedule another AI interview."
                )
        
        # Check if there's a pending invitation (not yet scheduled) for the same round
        # Allow rescheduling same round if candidate is in "selected_for_interview" (Conduct Rounds)
        # This allows conducting the same round multiple times
        existing_pending_invitation = await interview_webhook_collection.find_one({
            "applicantEmail": request.applicantEmail,
            "job_id": request.job_id,
            "round": request.round,
            "status": {"$ne": "submitted"}  # Only block if invitation sent but not yet scheduled
        })
        
        # If candidate is in "selected_for_interview" status, allow scheduling same round again
        # This enables conducting the same round multiple times
        if existing_pending_invitation and candidate_status != "selected_for_interview":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"An interview invitation for {request.round} has already been sent to this applicant. Please wait for them to schedule before sending another invitation for this round."
            )
        
        # If there's a pending invitation but candidate is in "selected_for_interview", 
        # cancel the old invitation to allow new one
        if existing_pending_invitation and candidate_status == "selected_for_interview":
            await interview_webhook_collection.update_one(
                {"webhook_id": existing_pending_invitation.get("webhook_id")},
                {
                    "$set": {
                        "status": "cancelled",
                        "cancelled_at": datetime.utcnow(),
                        "reason": "Replaced by new invitation for same round"
                    }
                }
            )
            print(f"ℹ️ Cancelling old invitation to allow rescheduling same round for {request.applicantEmail}")
        
        # Create unique webhook ID for this interview request
        webhook_id = str(uuid.uuid4())

        _ai_settings = None
        if is_ai_interview:
            from services.realtime_interview import normalize_interview_settings
            _ai_settings = normalize_interview_settings(request.ai_interview_settings)
            # remember as this job's default for the next candidate
            for _coll in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
                await _coll.update_one({"job_id": request.job_id}, {"$set": {"ai_interview_settings": _ai_settings}})
        
        # Create form link or AI interview link
        if is_ai_interview:
            # AI interview direct link
            # token = webhook_id (random UUID) so only the invited candidate can open the interview
            form_link = f"{frontend_url}/ai-interview?token={webhook_id}"
        else:
            # Regular interview scheduling form
            from urllib.parse import urlencode as _urlencode
            form_link = f"{frontend_url}/schedule-interview?" + _urlencode({
                "webhook_id": webhook_id, "applicantEmail": request.applicantEmail or "",
                "applicantName": request.applicantName or "", "orgEmail": request.orgEmail or "",
                "orgName": request.orgName or "", "round": request.round or "", "team": request.team or "",
            })
        
        # Store webhook mapping first to ensure correct matching
        await interview_webhook_collection.insert_one({
            "webhook_id": webhook_id,
            "applicantEmail": request.applicantEmail,
            "applicantName": request.applicantName,
            "orgEmail": request.orgEmail,
            "orgName": request.orgName,
            "round": request.round,
            "team": request.team if not is_ai_interview else "",
            "job_id": request.job_id,
            "location_type": request.location_type if not is_ai_interview else "ai_online",
            "is_ai_interview": is_ai_interview,
            "interview_link": form_link if is_ai_interview else "",
            "token_required": bool(is_ai_interview),
            "is_final_round": bool(getattr(request, "is_final_round", False)) and not is_ai_interview,
            "ai_interview_settings": _ai_settings if is_ai_interview else None,
            "created_at": datetime.utcnow()
        })
        
        # Update job-applied collection: set status to invitation_sent
        await job_applied_collection.update_one(
            {"job_id": request.job_id, "email": request.applicantEmail},
            {
                "$set": {
                    "status": "invitation_sent",
                    "updated_at": datetime.utcnow()
                }
            }
        )
        
        # Update status in job collections
        for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
            await collection.update_one(
                {
                    "job_id": request.job_id,
                    "applied_candidates.email": request.applicantEmail
                },
                {
                    "$set": {
                        "applied_candidates.$.status": "invitation_sent",
                        "applied_candidates.$.updated_at": datetime.utcnow()
                    }
                }
            )
        
        # Send email using email service (after status update to ensure it happens)
        try:
            if is_ai_interview:
                from services.email_service import send_ai_interview_invitation_email
                jd_file_path = None
                job = None
                for coll in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
                    job = await coll.find_one({"job_id": request.job_id})
                    if job:
                        break
                if job:
                    fp = (job.get("file_path") or "").strip()
                    if fp:
                        jd_file_path = _local_path_or_download_s3(static_dir, fp)  # S3 only
                try:
                    success = await send_ai_interview_invitation_email(
                    applicant_email=request.applicantEmail,
                    applicant_name=request.applicantName,
                    interview_link=form_link,
                    round_name=request.round,
                    org_name=request.orgName,
                    job_id=request.job_id,
                    jd_file_path=jd_file_path,
                    duration_minutes=(_ai_settings or {}).get("duration_minutes"),
                )
                finally:
                    if jd_file_path and job and is_s3_url((job.get("file_path") or "")) and str(jd_file_path).startswith(tempfile.gettempdir() or "/tmp"):
                        try:
                            os.unlink(jd_file_path)
                        except Exception:
                            pass
            else:
                # Regular interview scheduling email
                success = await send_interview_form_email(
                    applicant_email=request.applicantEmail,
                    applicant_name=request.applicantName,
                    form_link=form_link,
                    round_name=request.round,
                    org_name=request.orgName
                )
            
            if not success:
                print(f"⚠️ Warning: Email sending failed for {request.applicantEmail}, but status has been updated")
            else:
                # On successful AI interview invitation, deduct 1 AI interview credit
                if is_ai_interview:
                    _ai_paid = await users_collection.update_one(
                        {"email": org_email, "ai_interview_credits": {"$gte": 1}},
                        {"$inc": {"ai_interview_credits": -1}, "$set": {"updated_at": datetime.utcnow()}},
                    )
                    if _ai_paid.modified_count:
                        await _record_credit_event(org_email, -1,
                                                   f"AI interview sent to {request.applicantName} ({request.round})",
                                                   "ai_interview", request.job_id)
        except Exception as e:
            print(f"❌ Error sending interview form email: {e}")
            print(f"⚠️ Warning: Email sending failed for {request.applicantEmail}, but status has been updated")
            success = False
        
        # Return success even if email fails (status is updated, user can resend if needed)
        return {
            "success": True,
            "message": "Interview invitation sent successfully" if success else "Interview invitation created, but email sending failed. Please check email configuration.",
            "webhook_id": webhook_id,
            "email_sent": success
        }
            
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error sending interview form: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error sending interview form: {str(e)}"
        )


class CheckWebhookStatusRequest(BaseModel):
    webhook_id: str

@app.post("/api/check-webhook-status")
async def check_webhook_status(request: CheckWebhookStatusRequest):
    """
    Check if webhook has already been submitted
    """
    try:
        webhook_record = await interview_webhook_collection.find_one({
            "webhook_id": request.webhook_id
        })
        
        if not webhook_record:
            return {
                "success": True,
                "exists": False,
                "submitted": False
            }
        
        is_submitted = webhook_record.get("status") == "submitted"
        
        return {
            "success": True,
            "exists": True,
            "submitted": is_submitted,
            "data": {
                "selected_date": webhook_record.get("selected_date"),
                "selected_time": webhook_record.get("selected_time"),
                "location_type": webhook_record.get("location_type"),
                "location": webhook_record.get("location"),
                "submitted_at": webhook_record.get("submitted_at")
            } if is_submitted else None
        }
    except Exception as e:
        print(f"❌ Error checking webhook status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error checking webhook status: {str(e)}"
        )


class SubmitInterviewFormRequest(BaseModel):
    webhook_id: str
    selected_date: str
    selected_slot_id: str
    selected_time: str  # Format: "08:00 AM - 08:30 AM"

@app.post("/api/submit-interview-form")
async def submit_interview_form(request: SubmitInterviewFormRequest):
    """
    Receive interview form submission from applicant
    """
    _claimed_from = None  # status before we claimed this link (to undo on failure)
    try:
        # Find the webhook record
        webhook_record = await interview_webhook_collection.find_one({
            "webhook_id": request.webhook_id
        })
        
        if not webhook_record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Invalid webhook ID"
            )
        
        # Check if already submitted
        if webhook_record.get("status") == "submitted":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This interview has already been scheduled"
            )
        if webhook_record.get("status") == "cancelled":
            raise HTTPException(status_code=status.HTTP_410_GONE, detail="This interview link is no longer active.")
        _cand = await job_applied_collection.find_one(
            {"job_id": webhook_record.get("job_id"), "email": webhook_record.get("applicantEmail")}, {"status": 1})
        if (_cand or {}).get("status") in _CLOSED_CANDIDATE_STATUSES:
            raise HTTPException(status_code=status.HTTP_410_GONE, detail="This interview link is no longer active.")
        
        # Import required services
        from services.calendar_service import find_free_team_members_at_time, create_calendar_invite
        from services.meet_service import create_meet_space
        from services.email_service import send_interview_confirmation_emails
        import pytz
        from dateutil import parser
        
        ist = pytz.timezone("Asia/Kolkata")
        
        # Parse selected date and time
        date_str = request.selected_date
        time_str = request.selected_time.split(" - ")[0]  # Get start time
        
        # Parse date and time - handle format like "Wednesday 24-Dec-2025" and "05:00 PM"
        datetime_str = f"{date_str} {time_str}"
        try:
            selected_datetime = parser.parse(datetime_str)
            if selected_datetime.tzinfo is None:
                selected_datetime = ist.localize(selected_datetime)
            else:
                selected_datetime = selected_datetime.astimezone(ist)
        except Exception as e:
            # Fallback parsing
            print(f"⚠️ Error parsing datetime, trying alternative: {e}")
            # Try to parse slot_id format: 20251224_1700_1730
            slot_parts = request.selected_slot_id.split("_")
            if len(slot_parts) >= 3:
                date_part = slot_parts[0]  # 20251224
                time_part = slot_parts[1]  # 1700
                year = int(date_part[:4])
                month = int(date_part[4:6])
                day = int(date_part[6:8])
                hour = int(time_part[:2])
                minute = int(time_part[2:4])
                selected_datetime = ist.localize(datetime(year, month, day, hour, minute))
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Could not parse selected date/time: {datetime_str}"
                )
        
        end_datetime = selected_datetime + timedelta(minutes=30)

        # Only real bookable times: Monday-Friday, 08:00-18:00 IST, in the future, within the booking window
        _now_ist = datetime.now(ist)
        if (selected_datetime.weekday() >= 5 or selected_datetime.hour < 8 or end_datetime.hour > 18
                or (end_datetime.hour == 18 and end_datetime.minute > 0)
                or selected_datetime <= _now_ist
                or selected_datetime > _now_ist + timedelta(days=SLOT_SEARCH_CALENDAR_DAYS + 1)):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="This time slot is not available. Please choose one of the times shown.")

        # Claim this link first, so two clicks / two tabs can never book twice
        _claimed = await interview_webhook_collection.find_one_and_update(
            {"webhook_id": request.webhook_id, "status": {"$nin": ["submitted", "cancelled", "submitting"]}},
            {"$set": {"status": "submitting", "submitting_at": datetime.utcnow()}},
        )
        if not _claimed:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                                detail="This interview is already being scheduled or has already been scheduled.")
        _claimed_from = _claimed.get("status") or "pending"
        
        # Check if slot is still available (double-check before booking)
        # Get all booked slots for this organization and team
        booked_slots_check = await interview_webhook_collection.find({
            "orgEmail": webhook_record.get("orgEmail"),
            "team": webhook_record.get("team"),
            "status": "submitted",
            "selected_slot_id": request.selected_slot_id
        }).to_list(length=10)
        
        if booked_slots_check:
            # Slot is already booked by someone else
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This time slot has been booked by another applicant. Please refresh and select a different time."
            )
        
        # Get team members
        teams_data = await organization_teams_collection.find_one({
            "organization_email": webhook_record.get("orgEmail")
        })
        
        if not teams_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Team data not found"
            )
        
        teams = teams_data.get("teams", [])
        target_team = None
        for team in teams:
            if team.get("team_name") == webhook_record.get("team"):
                target_team = team
                break
        
        if not target_team:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Team not found"
            )
        
        # Find free team members at selected time
        free_members = find_free_team_members_at_time(
            target_team.get("members", []),
            selected_datetime,
            duration_minutes=30
        )
        
        if not free_members:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No team members are available at the selected time"
            )
        
        # Select only ONE interviewer (randomly from available members to distribute load)
        selected_interviewer = random.choice(free_members)
        interviewer_email = selected_interviewer.get("email")
        interviewer_name = selected_interviewer.get("name", interviewer_email)
        
        if not interviewer_email:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This time slot can't be booked right now. Please choose another time or contact the company."
            )
        
        # Get location_type from webhook record (set by organization when sending invitation)
        location_type = webhook_record.get("location_type", "online")
        location = None
        meeting_link = None
        
        # Always create a meeting link (even for offline interviews - for backup/virtual option).
        # If Google Meet cannot be created, store NO link: a placeholder like meet.google.com/new would
        # send the candidate and the interviewer into two different empty meetings.
        try:
            meeting_link = _real_meet_link(create_meet_space()) or None
        except Exception as e:
            print(f"⚠️ Error creating Meet space: {e}")
            meeting_link = None
        
        # Get job_id early (needed for location fetch)
        job_id = webhook_record.get("job_id")
        
        if location_type == "offline":
            # Fetch location from ongoing-jobs based on job_id
            location = None
            
            if job_id:
                # First check ongoing-jobs collection (as requested)
                job_details_for_location = await ongoing_jobs_collection.find_one({"job_id": job_id})
                
                # If not found in ongoing, check other collections as fallback
                if not job_details_for_location:
                    for collection in [open_jobs_collection, closed_jobs_collection]:
                        job_details_for_location = await collection.find_one({"job_id": job_id})
                        if job_details_for_location:
                            break
                
                if job_details_for_location:
                    location = job_details_for_location.get("location", "")
                    if not location:
                        print(f"⚠️ Job location not found for job_id: {job_id}")
                else:
                    print(f"⚠️ Job not found for job_id: {job_id}")
            else:
                print(f"⚠️ job_id not found in webhook record")
            
            # For offline: meeting_link is still created (as backup), but location is primary
        else:
            # Online: meeting_link is primary
            location_type = "online"
        
        # Get job details and JD file (S3 only: download to temp for email attachment)
        job_details = None
        jd_file_path = None
        for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
            job_details = await collection.find_one({"job_id": job_id})
            if job_details:
                jd_file_path_str = job_details.get("file_path", "")
                if jd_file_path_str:
                    jd_file_path = _local_path_or_download_s3(static_dir, jd_file_path_str)
                break

        # Get applicant resume (S3 only: download to temp for email attachment)
        applicant_email = webhook_record.get("applicantEmail")
        user_profile = await user_data_collection.find_one({"user_email": applicant_email})
        resume_file_path = None
        resume_url = ""
        if user_profile:
            resume_url = user_profile.get("resumeUrl") or user_profile.get("resume_url", "") or ""
            if resume_url:
                resume_file_path = _local_path_or_download_s3(static_dir, resume_url)
        
        # Prepare attendee emails - only applicant and one interviewer
        attendee_emails = [applicant_email, interviewer_email]
        interviewer_emails = [interviewer_email]  # Only one interviewer
        
        # Create calendar invite
        organizer_email = os.getenv("FROM_EMAIL") or os.getenv("FROM_email")
        # Details every invite must carry: role, company, round, date, time (IST), where to join
        _inv_job = await _find_job_any_state(job_id) or {}
        _inv_role = _inv_job.get("role") or "the open role"
        _inv_org = await organization_data_collection.find_one({"email": webhook_record.get("orgEmail")}, {"name": 1})
        _inv_company = (_inv_org or {}).get("name") or webhook_record.get("orgName") or ""
        _inv_round = webhook_record.get("round") or "Interview"
        _inv_when_date = selected_datetime.strftime("%A, %d %B %Y")
        _inv_when_time = f"{selected_datetime.strftime('%I:%M %p')} - {end_datetime.strftime('%I:%M %p')} IST"
        _inv_where = (f"Address: {location}" if location_type == "offline" and location
                      else (f"Meeting link: {meeting_link}" if meeting_link else "The meeting link will be shared by the company."))
        _inv_desc = (f"{_inv_round} for {_inv_role}" + (f" at {_inv_company}" if _inv_company else "")
                     + f"\nCandidate: {webhook_record.get('applicantName')}\nInterviewer: {interviewer_name}\n"
                     + f"Date: {_inv_when_date}\nTime: {_inv_when_time}\n{_inv_where}")
        if organizer_email:
            ics_content = create_calendar_invite(
                meeting_link=meeting_link,
                start_datetime=selected_datetime,
                end_datetime=end_datetime,
                summary=f"{_inv_round} - {_inv_role}" + (f" ({_inv_company})" if _inv_company else ""),
                description=_inv_desc,
                uid=f"interview-{request.webhook_id}@prism",
                organizer_email=organizer_email,
                attendee_emails=attendee_emails
            )
            
            # Send calendar invites via email
            password = os.getenv("EMAIL_PASSWORD")
            
            if password:
                for email_addr in attendee_emails:
                    try:
                        msg = MIMEMultipart()
                        msg["From"] = organizer_email
                        msg["To"] = email_addr
                        msg["Subject"] = (f"Calendar invite: {_inv_round} - {_inv_role}" + (f" at {_inv_company}" if _inv_company else "")
                                          + f" - {selected_datetime.strftime('%d %b, %I:%M %p')} IST")
                        from services.email_layout import render_email, paragraph, info_table, esc, link as _lnk
                        _is_interviewer = email_addr == interviewer_email
                        _rows = [("Role", esc(_inv_role))]
                        if _inv_company:
                            _rows.append(("Company", esc(_inv_company)))
                        _rows += [("Round", esc(_inv_round)),
                                  ("Candidate" if _is_interviewer else "Interviewer",
                                   esc(webhook_record.get("applicantName") or "") if _is_interviewer else esc(interviewer_name or "")),
                                  ("Date", esc(_inv_when_date)), ("Time", esc(_inv_when_time))]
                        if location_type == "offline" and location:
                            _rows.append(("Address", esc(location)))
                        if meeting_link:
                            _rows.append(("Meeting link" if location_type != "offline" else "Meeting link (backup)", _lnk(meeting_link, meeting_link)))
                        _alt = MIMEMultipart("alternative")
                        _alt.attach(MIMEText(_inv_desc.replace("\\n", "\n") + "\n\nThe calendar invite (invite.ics) is attached: open it to add the interview to your calendar.", "plain"))
                        _alt.attach(MIMEText(render_email(
                            title=f"{_inv_round} - {_inv_role}",
                            eyebrow="Calendar invite",
                            body_html=info_table(_rows)
                                      + paragraph("Open the attached invite.ics file to add this interview to your calendar."),
                            preheader=f"{_inv_when_date}, {_inv_when_time}",
                            footer_note="You received this because you are part of this interview.",
                        ), "html"))
                        msg.attach(_alt)
                        
                        part = MIMEText(ics_content, "calendar;method=REQUEST")
                        part.add_header("Content-Disposition", "attachment; filename=invite.ics")
                        msg.attach(part)
                        
                        with smtplib.SMTP("smtp.gmail.com", 587) as server:
                            server.starttls()
                            server.login(organizer_email, password)
                            server.sendmail(organizer_email, email_addr, msg.as_string())
                        print(f"✅ Calendar invite sent to {email_addr}")
                    except Exception as e:
                        print(f"⚠️ Error sending calendar invite to {email_addr}: {e}")
        
        # Create feedback form webhook ID first (needed for email)
        feedback_webhook_id = str(uuid.uuid4())
        frontend_url = get_frontend_base_url()
        feedback_form_link = f"{frontend_url}/interview-feedback?feedback_id={feedback_webhook_id}&webhook_id={request.webhook_id}"
        
        # Store feedback webhook mapping
        await interview_feedback_collection.insert_one({
            "feedback_id": feedback_webhook_id,
            "webhook_id": request.webhook_id,
            "is_final_round": bool(webhook_record.get("is_final_round", False)),
            "job_id": job_id,
            "applicant_email": applicant_email,
            "applicant_name": webhook_record.get("applicantName"),
            "interviewer_email": interviewer_email,
            "interviewer_name": interviewer_name,
            "round": webhook_record.get("round"),
            "interview_date": request.selected_date,
            "interview_time": request.selected_time,
            "meeting_link": meeting_link,
            "location_type": location_type,
            "location": location,
            "status": "pending",  # pending, submitted
            "created_at": datetime.utcnow()
        })
        
        # Previous rounds + AI transcript (S3 URL) for interviewer email
        previous_rounds_html, is_first_round, transcript_url = await _get_previous_rounds_and_transcript(
            job_id, applicant_email, static_dir
        )

        # Send confirmation emails (combined - includes feedback form link for interviewer)
        try:
            await send_interview_confirmation_emails(
                applicant_email=applicant_email,
                applicant_name=webhook_record.get("applicantName"),
                interviewer_emails=interviewer_emails,
                interview_date=request.selected_date,
                interview_time=request.selected_time,
                meeting_link=meeting_link,
                round_name=webhook_record.get("round"),
                org_name=webhook_record.get("orgName"),
                job_id=job_id,
                location_type=location_type,
                location=location,
                feedback_form_link=feedback_form_link,
                jd_file_path=str(jd_file_path) if jd_file_path else None,
                resume_file_path=str(resume_file_path) if resume_file_path else None,
                previous_rounds_section=previous_rounds_html,
                is_first_round=is_first_round,
                transcript_url=transcript_url,
            )
        finally:
            # Clean up temp files if we downloaded from S3
            tmp_prefix = tempfile.gettempdir() or "/tmp"
            if jd_file_path and job_details and is_s3_url((job_details.get("file_path") or "")) and str(jd_file_path).startswith(tmp_prefix):
                try:
                    os.unlink(jd_file_path)
                except Exception:
                    pass
            if resume_file_path and resume_url and is_s3_url(resume_url) and str(resume_file_path).startswith(tmp_prefix):
                try:
                    os.unlink(resume_file_path)
                except Exception:
                    pass
        
        # Log the submission (print to console as requested)
        print("\n" + "="*80)
        print("📅 INTERVIEW SCHEDULING FORM SUBMISSION")
        print("="*80)
        print(f"Applicant Name: {webhook_record.get('applicantName')}")
        print(f"Applicant Email: {applicant_email}")
        print(f"Organization Name: {webhook_record.get('orgName')}")
        print(f"Organization Email: {webhook_record.get('orgEmail')}")
        print(f"Round: {webhook_record.get('round')}")
        print(f"Team: {webhook_record.get('team')}")
        print(f"Job ID: {job_id}")
        print(f"Selected Date: {request.selected_date}")
        print(f"Selected Time: {request.selected_time}")
        print(f"Slot ID: {request.selected_slot_id}")
        print(f"Meeting Link: {meeting_link}")
        print(f"Selected Interviewer: {interviewer_name} ({interviewer_email})")
        print(f"Total Free Interviewers Available: {len(free_members)}")
        print(f"Webhook ID: {request.webhook_id}")
        print("="*80 + "\n")
        
        # Update webhook record with submission
        await interview_webhook_collection.update_one(
            {"webhook_id": request.webhook_id},
            {
                "$set": {
                    "selected_date": request.selected_date,
                    "selected_time": request.selected_time,
                    "selected_slot_id": request.selected_slot_id,
                    "meeting_link": meeting_link,
                    "location_type": location_type,
                    "location": location,
                    "interviewer_email": interviewer_email,
                    "interviewer_name": interviewer_name,
                    "selected_datetime": selected_datetime.isoformat(),
                    "submitted_at": datetime.utcnow(),
                    "status": "submitted"
                }
            }
        )
        
        # Update job-applied collection: add to ongoing_rounds and update status
        await job_applied_collection.update_one(
            {"job_id": job_id, "email": applicant_email, "status": {"$nin": list(_CLOSED_CANDIDATE_STATUSES)}},
            {
                "$set": {
                    "status": "processing",  # Move to ongoing rounds
                    "updated_at": datetime.utcnow()
                },
                "$push": {
                    "ongoing_rounds": {
                        "round": webhook_record.get("round"),
                        "interviewer_email": interviewer_email,
                        "interviewer_name": interviewer_name,
                        "interview_date": request.selected_date,
                        "interview_time": request.selected_time,
                        "meeting_link": meeting_link,
                        "location_type": location_type,
                        "location": location,
                        "scheduled_at": datetime.utcnow(),
                        "feedback_id": feedback_webhook_id,
                        "status": "scheduled"
                    }
                }
            }
        )
        
        # Update status in job collections (from invitation_sent to processing)
        for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
            await collection.update_one(
                {
                    "job_id": job_id,
                    "applied_candidates.email": applicant_email
                },
                {
                    "$set": {
                        "applied_candidates.$.status": "processing",
                        "applied_candidates.$.updated_at": datetime.utcnow()
                    }
                }
            )
        
        return {
            "success": True,
            "message": "Interview scheduled successfully",
            "data": {
                "applicantName": webhook_record.get('applicantName'),
                "applicantEmail": applicant_email,
                "orgName": webhook_record.get('orgName'),
                "orgEmail": webhook_record.get('orgEmail'),
                "round": webhook_record.get('round'),
                "team": webhook_record.get('team'),
                "selected_date": request.selected_date,
                "selected_time": request.selected_time,
                "meeting_link": meeting_link,
                "location_type": location_type,
                "location": location,
                "interviewer": interviewer_name,
                "interviewer_email": interviewer_email
            }
        }
        
    except HTTPException:
        if _claimed_from is not None:  # booking did not finish: free the link again
            await interview_webhook_collection.update_one(
                {"webhook_id": request.webhook_id, "status": "submitting"}, {"$set": {"status": _claimed_from}})
        raise
    except Exception as e:
        print(f"❌ Error submitting interview form: {e}")
        if _claimed_from is not None:
            await interview_webhook_collection.update_one(
                {"webhook_id": request.webhook_id, "status": "submitting"}, {"$set": {"status": _claimed_from}})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Something went wrong while scheduling. Please try again."
        )

async def _on_interview_rescheduled(feedback_record: dict, job_id: str, applicant_email: str, round_name: str) -> None:
    """Interviewer asked to reschedule: remove the old event from both calendars and tell HR to send a new invite."""
    import pytz
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText
    from services.calendar_service import create_calendar_invite
    from services.email_layout import render_email, paragraph, info_table, esc
    try:
        wid = feedback_record.get("webhook_id")
        webhook = await interview_webhook_collection.find_one({"webhook_id": wid}) if wid else None
        job = await _find_job_any_state(job_id) or {}
        role = job.get("role") or "the open role"
        org_email = (webhook or {}).get("orgEmail") or (job.get("company") or {}).get("email") or ""
        org = await organization_data_collection.find_one({"email": org_email}, {"name": 1}) if org_email else None
        company = (org or {}).get("name") or (job.get("company") or {}).get("name") or ""
        cand_name = feedback_record.get("applicant_name") or (webhook or {}).get("applicantName") or applicant_email
        interviewer = feedback_record.get("interviewer_email") or (webhook or {}).get("interviewer_email") or ""
        when = ""
        organizer = os.getenv("FROM_EMAIL") or os.getenv("FROM_email")
        password = os.getenv("EMAIL_PASSWORD")
        # 1) cancel the old calendar event (same UID as the original invite)
        if webhook and webhook.get("selected_datetime") and organizer and password:
            ist = pytz.timezone("Asia/Kolkata")
            start = datetime.fromisoformat(webhook["selected_datetime"])
            start = ist.localize(start) if start.tzinfo is None else start
            end = start + timedelta(minutes=30)
            when = f"{start.astimezone(ist).strftime('%A, %d %B %Y, %I:%M %p')} IST"
            ics = create_calendar_invite(
                meeting_link=webhook.get("meeting_link") or "", start_datetime=start, end_datetime=end,
                summary=f"Cancelled: {round_name} - {role}", description="This interview time is cancelled. A new time will be sent.",
                organizer_email=organizer, attendee_emails=[e for e in (applicant_email, interviewer) if e],
                uid=f"interview-{wid}@prism", method="CANCEL", sequence=1)
            for addr in [e for e in (applicant_email, interviewer) if e]:
                try:
                    msg = MIMEMultipart()
                    msg["From"] = organizer
                    msg["To"] = addr
                    msg["Subject"] = f"Cancelled: {round_name} - {role}" + (f" at {company}" if company else "") + f" ({when})"
                    alt = MIMEMultipart("alternative")
                    alt.attach(MIMEText(f"The interview on {when} is cancelled and will be rescheduled. "
                                        "A new invitation with a new time will follow. The attached update removes the old time from your calendar.", "plain"))
                    alt.attach(MIMEText(render_email(
                        title=f"{round_name} - {role}: time cancelled",
                        eyebrow="Calendar update",
                        body_html=info_table([("Role", esc(role)), ("Round", esc(round_name)),
                                              ("Candidate" if addr == interviewer else "Company", esc(cand_name if addr == interviewer else company or "-")),
                                              ("Cancelled time", esc(when))])
                                  + paragraph("This interview time is cancelled and will be rescheduled. A new invitation with a new time will follow.")
                                  + paragraph("Open the attached file to remove the old time from your calendar."),
                        preheader=f"Interview on {when} cancelled - it will be rescheduled",
                        footer_note="You received this because you are part of this interview.",
                    ), "html"))
                    msg.attach(alt)
                    part = MIMEText(ics, "calendar;method=CANCEL")
                    part.add_header("Content-Disposition", "attachment; filename=cancel.ics")
                    msg.attach(part)
                    with smtplib.SMTP("smtp.gmail.com", 587) as server:
                        server.starttls()
                        server.login(organizer, password)
                        server.sendmail(organizer, addr, msg.as_string())
                except Exception as e:
                    print(f"⚠️ Could not send calendar cancellation to {addr}: {e}")
        # 2) tell HR to send a new invite
        if org_email:
            from services.email_service import send_mail
            html = render_email(
                title="Interview needs a new time",
                eyebrow="Action needed",
                body_html=paragraph("The interviewer marked this interview as <strong>reschedule required</strong>. "
                                    "The candidate has been told a new time will follow, and the old time was removed from both calendars.")
                          + info_table([("Candidate", esc(cand_name)), ("Role", esc(role)), ("Round", esc(round_name)),
                                        ("Interviewer", esc(interviewer or "-")), ("Original time", esc(when or "-"))])
                          + paragraph("Next step: open <strong>Manage Jobs &gt; Conduct Rounds</strong> and send a new invitation for this round."),
                preheader=f"{cand_name}: {round_name} needs a new time",
                footer_note=f"You received this because you manage hiring for {company or 'your company'} on PRISM.",
            )
            send_mail(to_emails=org_email, subject=f"Reschedule needed: {cand_name} - {round_name} ({role})",
                      message=f"The interviewer asked to reschedule {cand_name}'s {round_name} for {role}"
                              + (f" (was {when})" if when else "") + ". Send a new invitation from Manage Jobs > Conduct Rounds.",
                      password=password, from_email=organizer, html_content=html)
    except Exception as e:
        print(f"⚠️ Reschedule follow-up failed: {e}")


class InterviewFeedbackRequest(BaseModel):
    feedback_id: str
    candidate_attended: str  # "yes", "no", "reschedule"
    technical_configuration: int  # 1-5
    technical_customization: int  # 1-5
    communication_skills: int  # 1-5
    leadership_abilities: int  # 1-5
    enthusiasm: int  # 1-5
    teamwork: int  # 1-5
    attitude: int  # 1-5
    comments: str = ""  # Optional comments
    interview_outcome: str  # "selected", "proceed", "rejected"

@app.post("/api/submit-interview-feedback")
async def submit_interview_feedback(request: InterviewFeedbackRequest):
    """
    Receive interview feedback form submission from interviewer
    """
    try:
        # Find the feedback record
        feedback_record = await interview_feedback_collection.find_one({
            "feedback_id": request.feedback_id
        })
        
        if not feedback_record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Invalid feedback ID"
            )
        
        # Check if already submitted
        if feedback_record.get("status") == "submitted":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Feedback has already been submitted for this interview"
            )
        if request.candidate_attended == "yes":
            _final = bool(feedback_record.get("is_final_round"))
            if request.interview_outcome == "final_review" and _final:
                request.interview_outcome = "proceed"  # older form: same meaning (HR decides)
            if request.interview_outcome not in ("proceed", "rejected"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Please choose Proceed or Rejected. Only HR can select a candidate (after the final round).")

        job_id = feedback_record.get("job_id")
        applicant_email = feedback_record.get("applicant_email")
        round_name = feedback_record.get("round")
        
        # Prepare round details
        round_details = {
            "round": round_name,
            "interviewer_email": feedback_record.get("interviewer_email"),
            "interviewer_name": feedback_record.get("interviewer_name"),
            "interview_date": feedback_record.get("interview_date"),
            "interview_time": feedback_record.get("interview_time"),
            "feedback_submitted_at": datetime.utcnow(),
            "candidate_attended": request.candidate_attended
        }
        
        # Handle based on candidate_attended
        if request.candidate_attended == "no":
            # Candidate didn't attend - reject
            round_details["interview_outcome"] = "rejected"
            round_details["reason"] = "Candidate did not attend"
            round_details["scores"] = None
            
            # Update job-applied: move to previous_rounds, update status
            await job_applied_collection.update_one(
                {"job_id": job_id, "email": applicant_email},
                {
                    "$set": {"status": "rejected", "updated_at": datetime.utcnow()},
                    "$pull": {"ongoing_rounds": {"feedback_id": request.feedback_id}},
                    "$push": {"previous_rounds": round_details}
                }
            )
            
            # Update status in job collections
            for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
                await collection.update_one(
                    {
                        "job_id": job_id,
                        "applied_candidates.email": applicant_email
                    },
                    {
                        "$set": {
                            "applied_candidates.$.status": "rejected",
                            "applied_candidates.$.updated_at": datetime.utcnow()
                        }
                    }
                )
        
        elif request.candidate_attended == "reschedule":
            # Reschedule - no scores, just note
            round_details["interview_outcome"] = "reschedule"
            round_details["reason"] = "Interview needs to be rescheduled"
            round_details["scores"] = {
                "technical_configuration": 0,
                "technical_customization": 0,
                "communication_skills": 0,
                "leadership_abilities": 0,
                "enthusiasm": 0,
                "teamwork": 0,
                "attitude": 0
            }
            
            # Update job-applied: move to previous_rounds, change status to selected_for_interview (so they can be rescheduled)
            # First, get the current document to find the exact ongoing_round to remove
            applicant_doc = await job_applied_collection.find_one(
                {"job_id": job_id, "email": applicant_email}
            )
            
            if applicant_doc and applicant_doc.get("ongoing_rounds"):
                # Find and remove the specific ongoing round by feedback_id
                ongoing_rounds = applicant_doc.get("ongoing_rounds", [])
                updated_ongoing_rounds = [
                    round_item for round_item in ongoing_rounds 
                    if round_item.get("feedback_id") != request.feedback_id
                ]
                
                await job_applied_collection.update_one(
                    {"job_id": job_id, "email": applicant_email},
                    {
                        "$set": {
                            "status": "selected_for_interview",
                            "updated_at": datetime.utcnow(),
                            "ongoing_rounds": updated_ongoing_rounds
                        },
                        "$push": {"previous_rounds": round_details}
                    }
                )
            else:
                # Fallback: use $pull if document structure is different
                await job_applied_collection.update_one(
                    {"job_id": job_id, "email": applicant_email},
                    {
                        "$set": {"status": "selected_for_interview", "updated_at": datetime.utcnow()},
                        "$pull": {"ongoing_rounds": {"feedback_id": request.feedback_id}},
                        "$push": {"previous_rounds": round_details}
                    }
                )
            
            # Update status in job collections
            for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
                await collection.update_one(
                    {
                        "job_id": job_id,
                        "applied_candidates.email": applicant_email
                    },
                    {
                        "$set": {
                            "applied_candidates.$.status": "selected_for_interview",
                            "applied_candidates.$.updated_at": datetime.utcnow()
                        }
                    }
                )
        
        elif feedback_record.get("is_final_round") and request.interview_outcome != "rejected":  # final round went well: HR decides
            round_details["scores"] = {
                "technical_configuration": request.technical_configuration,
                "technical_customization": request.technical_customization,
                "communication_skills": request.communication_skills,
                "leadership_abilities": request.leadership_abilities,
                "enthusiasm": request.enthusiasm,
                "teamwork": request.teamwork,
                "attitude": request.attitude,
            }
            round_details["interview_outcome"] = "final_review"
            round_details["is_final_round"] = True
            if request.comments:
                round_details["comments"] = request.comments
            await job_applied_collection.update_one(
                {"job_id": job_id, "email": applicant_email},
                {"$set": {"status": "hr_decision_pending", "updated_at": datetime.utcnow()},
                 "$pull": {"ongoing_rounds": {"feedback_id": request.feedback_id}},
                 "$push": {"previous_rounds": round_details}})
            for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
                await collection.update_one(
                    {"job_id": job_id, "applied_candidates.email": applicant_email},
                    {"$set": {"applied_candidates.$.status": "hr_decision_pending",
                              "applied_candidates.$.updated_at": datetime.utcnow()}})

        else:  # candidate_attended == "yes"
            # Candidate attended - process scores and outcome
            scores = {
                "technical_configuration": request.technical_configuration,
                "technical_customization": request.technical_customization,
                "communication_skills": request.communication_skills,
                "leadership_abilities": request.leadership_abilities,
                "enthusiasm": request.enthusiasm,
                "teamwork": request.teamwork,
                "attitude": request.attitude
            }
            
            round_details["scores"] = scores
            round_details["interview_outcome"] = request.interview_outcome
            if request.comments:
                round_details["comments"] = request.comments
            
            if request.interview_outcome == "rejected":
                # Rejected - move to previous_rounds, update status
                await job_applied_collection.update_one(
                    {"job_id": job_id, "email": applicant_email},
                    {
                        "$set": {"status": "rejected", "updated_at": datetime.utcnow()},
                        "$pull": {"ongoing_rounds": {"feedback_id": request.feedback_id}},
                        "$push": {"previous_rounds": round_details}
                    }
                )
                
                # Update status in job collections
                for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
                    await collection.update_one(
                        {
                            "job_id": job_id,
                            "applied_candidates.email": applicant_email
                        },
                        {
                            "$set": {
                                "applied_candidates.$.status": "rejected",
                                "applied_candidates.$.updated_at": datetime.utcnow()
                            }
                        }
                    )
            
            elif request.interview_outcome == "proceed":
                # Proceed to next round - move to selected_for_interview status
                await job_applied_collection.update_one(
                    {"job_id": job_id, "email": applicant_email},
                    {
                        "$set": {"status": "selected_for_interview", "updated_at": datetime.utcnow()},
                        "$pull": {"ongoing_rounds": {"feedback_id": request.feedback_id}},
                        "$push": {"previous_rounds": round_details}
                    }
                )
                
                # Update status in job collections
                for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
                    await collection.update_one(
                        {
                            "job_id": job_id,
                            "applied_candidates.email": applicant_email
                        },
                        {
                            "$set": {
                                "applied_candidates.$.status": "selected_for_interview",
                                "applied_candidates.$.updated_at": datetime.utcnow()
                            }
                        }
                    )
            
            elif request.interview_outcome == "selected":
                # Selected - final selection
                await job_applied_collection.update_one(
                    {"job_id": job_id, "email": applicant_email},
                    {
                        "$set": {"status": "selected", "updated_at": datetime.utcnow()},
                        "$pull": {"ongoing_rounds": {"feedback_id": request.feedback_id}},
                        "$push": {"previous_rounds": round_details}
                    }
                )
                
                # Update status in job collections
                for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
                    await collection.update_one(
                        {
                            "job_id": job_id,
                            "applied_candidates.email": applicant_email
                        },
                        {
                            "$set": {
                                "applied_candidates.$.status": "selected",
                                "applied_candidates.$.updated_at": datetime.utcnow()
                            }
                        }
                    )
        
        # This round is finished: its invite must no longer show as "upcoming"
        if feedback_record.get("webhook_id"):
            await interview_webhook_collection.update_one(
                {"webhook_id": feedback_record["webhook_id"]},
                {"$set": {"status": "completed", "completed_at": datetime.utcnow(),
                          "outcome": request.interview_outcome if request.candidate_attended == "yes" else request.candidate_attended}})

        # Tell the candidate what happened in this round
        if request.candidate_attended == "no":
            _event = "no_show"
        elif request.candidate_attended == "reschedule":
            _event = "round_rescheduled"
        else:
            _event = "" if (feedback_record.get("is_final_round") and request.interview_outcome != "rejected") else \
                {"rejected": "rejected", "proceed": "round_cleared"}.get(request.interview_outcome, "")
        if _event:
            await _notify_candidate_for_job(job_id, applicant_email, _event, round_name=round_name or "",
                                            name=feedback_record.get("applicant_name", ""))
        if request.candidate_attended == "reschedule":
            await _on_interview_rescheduled(feedback_record, job_id, applicant_email, round_name or "")

        # Mark feedback as submitted
        await interview_feedback_collection.update_one(
            {"feedback_id": request.feedback_id},
            {
                "$set": {
                    "status": "submitted",
                    "submitted_at": datetime.utcnow(),
                    "feedback_data": {
                        "candidate_attended": request.candidate_attended,
                        "technical_configuration": request.technical_configuration,
                        "technical_customization": request.technical_customization,
                        "communication_skills": request.communication_skills,
                        "leadership_abilities": request.leadership_abilities,
                        "enthusiasm": request.enthusiasm,
                        "teamwork": request.teamwork,
                        "attitude": request.attitude,
                        "comments": request.comments or "",
                        "interview_outcome": "final_review" if (feedback_record.get("is_final_round") and request.candidate_attended == "yes" and request.interview_outcome != "rejected") else request.interview_outcome
                    }
                }
            }
        )
        
        return {
            "success": True,
            "message": "Feedback submitted successfully"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error submitting feedback: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error submitting feedback: {str(e)}"
        )

@app.post("/api/check-feedback-status")
async def check_feedback_status(request: Dict[str, Any] = Body(...)):
    """
    Check if feedback form has already been submitted
    """
    try:
        feedback_id = request.get("feedback_id")
        if not feedback_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="feedback_id is required"
            )
        
        feedback_record = await interview_feedback_collection.find_one({
            "feedback_id": feedback_id
        })
        
        if not feedback_record:
            return {
                "success": True,
                "exists": False,
                "submitted": False
            }
        
        is_submitted = feedback_record.get("status") == "submitted"
        
        return {
            "success": True,
            "exists": True,
            "submitted": is_submitted,
            "is_final_round": bool(feedback_record.get("is_final_round", False)),
            "round": feedback_record.get("round", ""),
            "applicant_name": feedback_record.get("applicant_name", ""),
        }
    except Exception as e:
        print(f"❌ Error checking feedback status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error checking feedback status: {str(e)}"
        )


# ==================== OFFER MANAGEMENT ENDPOINTS ====================

class SendOfferLetterRequest(BaseModel):
    applicantEmail: str
    applicantName: str
    orgEmail: str
    orgName: str
    job_id: str

@app.post("/api/send-offer-letter")
async def send_offer_letter(
    applicantEmail: str = Form(...),
    applicantName: str = Form(...),
    orgEmail: str = Form(...),
    orgName: str = Form(...),
    job_id: str = Form(...),
    offer_letter: UploadFile = File(...),
    current_user: dict = Depends(get_current_user)
):
    """
    Send offer letter to candidate with accept/reject webhook form
    """
    try:
        # Verify user is an organization
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        # The job must belong to the caller's company and the candidate must have applied to it
        await _require_org_job(job_id, current_user)
        if not await job_applied_collection.find_one({"job_id": job_id, "email": applicantEmail}, {"_id": 1}):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="This candidate has not applied to this job")
        _cur = await job_applied_collection.find_one({"job_id": job_id, "email": applicantEmail}, {"status": 1})
        if (_cur or {}).get("status") not in ("selected", "offer_sent"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="An offer can only be sent after the candidate is marked Selected.")
        orgEmail = get_org_email(current_user)
        _org_doc = await organization_data_collection.find_one({"email": orgEmail}, {"name": 1})
        if _org_doc and _org_doc.get("name"):
            orgName = _org_doc["name"]  # emails always show the real company name
        
        _offer_job_id, _offer_email = job_id, applicantEmail
        # Save offer letter to S3 only
        file_ext = os.path.splitext(offer_letter.filename)[1] or ""
        content = await offer_letter.read()
        try:
            file_path = upload_bytes_to_s3(
                content,
                key_prefix="offers",
                file_extension=file_ext,
                content_type=offer_letter.content_type,
            )
        except ValueError as e:
            print(f"❌ S3 not configured: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="File storage (S3) is not configured. Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, S3_BUCKET_NAME and AWS_REGION in .env."
            )
        
        # Create webhook ID for offer response
        webhook_id = str(uuid.uuid4())
        frontend_url = get_frontend_base_url()
        form_link = f"{frontend_url}/offer-response?offer_id={webhook_id}"
        
        # Store offer webhook (store S3 URL or local path)
        await offer_webhook_collection.update_many(
            {"job_id": _offer_job_id, "applicantEmail": _offer_email, "status": "pending"},
            {"$set": {"status": "superseded", "superseded_at": datetime.utcnow()}},
        )
        await offer_webhook_collection.insert_one({
            "webhook_id": webhook_id,
            "applicantEmail": applicantEmail,
            "applicantName": applicantName,
            "orgEmail": orgEmail,
            "orgName": orgName,
            "job_id": job_id,
            "offer_letter_path": file_path,
            "status": "pending",  # pending, accepted, rejected
            "created_at": datetime.utcnow()
        })
        
        # Update status to offer_sent
        await job_applied_collection.update_one(
            {"job_id": job_id, "email": applicantEmail},
            {
                "$set": {
                    "status": "offer_sent",
                    "updated_at": datetime.utcnow()
                }
            }
        )
        
        # Update status in job collections
        for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
            await collection.update_one(
                {
                    "job_id": job_id,
                    "applied_candidates.email": applicantEmail
                },
                {
                    "$set": {
                        "applied_candidates.$.status": "offer_sent",
                        "applied_candidates.$.updated_at": datetime.utcnow()
                    }
                }
            )
        
        # Get job role from open, ongoing, or closed jobs
        job_details = await open_jobs_collection.find_one({"job_id": job_id})
        if job_details is None:
            job_details = await ongoing_jobs_collection.find_one({"job_id": job_id})
        if job_details is None:
            job_details = await closed_jobs_collection.find_one({"job_id": job_id})
        job_role = job_details.get("role", "the position") if job_details else "the position"
        
        # Send email with offer letter (S3 only: download to temp for attachment)
        from services.email_service import send_offer_letter_email
        offer_local_path = _local_path_or_download_s3(static_dir, file_path)
        try:
            success = await send_offer_letter_email(
                applicant_email=applicantEmail,
                applicant_name=applicantName,
                org_name=orgName,
                job_role=job_role,
                offer_letter_path=offer_local_path or "",
                form_link=form_link
            )
        finally:
            if offer_local_path and is_s3_url(file_path) and offer_local_path.startswith(tempfile.gettempdir() or "/tmp"):
                try:
                    os.unlink(offer_local_path)
                except Exception:
                    pass
        return {
            "success": True,
            "message": "Offer letter sent successfully" if success else "Offer letter created, but email sending failed",
            "webhook_id": webhook_id,
            "email_sent": success
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error sending offer letter: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error sending offer letter: {str(e)}"
        )


class AutoOfferRequest(BaseModel):
    applicantEmail: EmailStr
    applicantName: str
    orgEmail: EmailStr
    orgName: str
    job_id: str

    start_date: str
    end_date: Optional[str] = None
    duration: str
    annual_ctc: str
    currency: str
    pay_frequency: str
    benefits: str


def _build_offer_docx_from_template(
    template_path: Path,
    request: AutoOfferRequest,
    job_role: str,
    org_data: Optional[Dict[str, Any]] = None,
    employment_type: Optional[str] = None,
) -> Path:
    """Fill Offer_Letter_Template.docx with request, job, and org data.
    DOCX must use these exact placeholder strings (curly or bracket style):
    Company: {{COMPANY_NAME}} / [COMPANY NAME] / [Company Name], [Company Address...], [Phone], [HR Phone Number], [www.company.com]
    Job: Ref: job id -> Ref: <job_id>, [Job Title], [Full-Time / Part-Time / Contract]
    Candidate: [Candidate Full Name], [Candidate First Name], [candidate@email.com]
    Dates: [DD Month YYYY] (end date or Permanent), [e.g., 12 months / Permanent...], [e.g., ₹X,XX,XXX per annum...], [Monthly / Bi-weekly / Weekly], [Health Insurance, PF...]
    """
    doc = Document(str(template_path))

    # Basic pieces
    first_name = (request.applicantName or "").split()[0] if request.applicantName else ""
    today_str = (datetime.utcnow() + timedelta(hours=5, minutes=30)).strftime("%d %B %Y").lstrip("0")

    org_name = request.orgName or (org_data or {}).get("name", "")
    org_location = (org_data or {}).get("location", "")
    org_phone = (org_data or {}).get("number", "")
    org_website = (org_data or {}).get("website", "")
    employment = employment_type or ""

    def _nice_date(value):
        try:
            return datetime.fromisoformat(str(value).strip()[:10]).strftime("%d %B %Y").lstrip("0")
        except Exception:
            return value or ""

    # Format end date nicely if provided; else treat as \"Not mentioned\" when empty
    end_formatted = ""
    if request.end_date:
        try:
            end_dt = datetime.fromisoformat(request.end_date)
            end_formatted = end_dt.strftime("%d %B %Y").lstrip("0")
        except Exception:
            end_formatted = request.end_date
    else:
        end_formatted = "Not applicable"

    # Mapping supports both {{PLACEHOLDER}} style and [Placeholder] style from the sample template
    mapping: Dict[str, str] = {
        # Curly placeholders
        "{{COMPANY_NAME}}": org_name,
        "{{CANDIDATE_NAME}}": request.applicantName,
        "{{CANDIDATE_FIRST_NAME}}": first_name,
        "{{ROLE}}": job_role or "the position",
        "{{START_DATE}}": _nice_date(request.start_date),
        "{{END_DATE}}": end_formatted,
        "{{DURATION}}": request.duration,
        "{{ANNUAL_CTC}}": f"{request.currency} {request.annual_ctc}",
        "{{PAY_FREQUENCY}}": request.pay_frequency,
        "{{BENEFITS}}": request.benefits,
        "{{JOB_ID}}": "PRISM/" + (request.job_id or "").replace("job_", "")[:8].upper(),
        "{{TODAY_DATE}}": today_str,
        "{{COMPANY_ADDRESS}}": org_location,
        "{{COMPANY_PHONE}}": org_phone,
        "{{COMPANY_WEBSITE}}": org_website,
        "{{CANDIDATE_EMAIL}}": request.applicantEmail,
        "{{EMPLOYMENT_TYPE}}": employment,
        # Bracket-style placeholders used in the provided sample
        "[COMPANY NAME]": org_name,
        "[Company Address, City, State – ZIP]": org_location,
        "[Phone]": org_phone,
        "[HR Email]": (org_data or {}).get("email", "") or request.orgEmail,
        "[www.company.com]": org_website,
        "Ref: job id": "Ref: PRISM/" + (request.job_id or "").replace("job_", "")[:8].upper(),
        "[Candidate Full Name]": request.applicantName,
        "[Candidate Address, City – ZIP]": "",  # fill from candidate profile if available later
        "[candidate@email.com]": request.applicantEmail,
        "[Job Title]": job_role or "the position",
        "[Candidate First Name]": first_name,
        "[DD Month YYYY]": end_formatted,
        "[Full-Time / Part-Time / Contract]": employment,
        "[Office Address / Remote / Hybrid]": org_location,
        "[e.g., 12 months / Permanent / Probation Period: 3 months]": request.duration,
        "[e.g., ₹X,XX,XXX per annum / $XX,XXX per year]": f"{request.currency} {request.annual_ctc} per annum",
        "[Monthly / Bi-weekly / Weekly]": request.pay_frequency,
        "[Health Insurance, PF, Gratuity, ESOPs, etc.]": request.benefits,
        "[Acceptance Deadline Date]": "",  # can be computed from start_date if needed
        "[Company Name]": org_name,
        "[HR Phone Number]": org_phone,
        "[DD/MM/YYYY]": "",  # acceptance signature date left blank
    }

    def replace_in_paragraph(paragraph):
        for key, val in mapping.items():
            if key in paragraph.text:
                paragraph.text = paragraph.text.replace(key, val)

    def tidy_separators(paragraph):
        text = paragraph.text
        if "|" not in text:
            return
        parts = [p.strip() for p in text.split("|")]
        kept = [p for p in parts if p]
        cleaned = "  |  ".join(kept)
        if cleaned != text.strip():
            paragraph.text = cleaned

    # Replace placeholders in body paragraphs
    for paragraph in doc.paragraphs:
        replace_in_paragraph(paragraph)
        tidy_separators(paragraph)
    # Replace placeholders in tables (e.g. footer with [Company Name], [HR Phone Number])
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    replace_in_paragraph(paragraph)

    # Try to insert company logo at top if we have a logo_path
    logo_path = (org_data or {}).get("logo_path") if org_data else None
    if logo_path:
        logo_path = str(logo_path).strip()
        logo_local: Optional[str] = None
        try:
            if is_s3_url(logo_path):
                logo_local = _local_path_or_download_s3(static_dir, logo_path)
            else:
                logo_local = logo_path
        except Exception as e:
            print(f"⚠️ Failed to download logo for offer template: {e}")
            logo_local = None

        if logo_local:
            try:
                # Insert logo as a centered image at the very top of the first page
                if doc.paragraphs:
                    first_para = doc.paragraphs[0]
                    logo_para = first_para.insert_paragraph_before()
                else:
                    logo_para = doc.add_paragraph()
                logo_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = logo_para.add_run()
                run.add_picture(logo_local, width=Inches(1.5))
            except Exception as e:
                print(f"⚠️ Adding logo to offer template failed: {e}")

    tmp_dir = Path(tempfile.gettempdir())
    out_path = tmp_dir / f"offer_{request.job_id}_{uuid.uuid4().hex}.docx"
    doc.save(str(out_path))
    return out_path


def _convert_docx_to_pdf_safe(docx_path: Path) -> Path:
    """
    Convert DOCX to PDF using docx2pdf.
    If conversion fails, fall back to returning the DOCX path (caller can still send DOCX).
    """
    try:
        pdf_path = docx_path.with_suffix(".pdf")
        docx2pdf_convert(str(docx_path), str(pdf_path))
        if pdf_path.exists():
            return pdf_path
    except Exception as e:
        print(f"⚠️ DOCX->PDF conversion failed, sending DOCX instead: {e}")
    return docx_path


@app.post("/api/send-offer-letter-auto")
async def send_offer_letter_auto(
    request: AutoOfferRequest,
    current_user: dict = Depends(get_current_user),
):
    """
    Generate offer letter from Offer_Letter_Template.docx, upload (PDF/DOCX) to S3, and send email.
    Mirrors send_offer_letter but does not require manual file upload.
    """
    try:
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can access this endpoint"
            )

        # The job must belong to the caller's company and the candidate must have applied to it
        await _require_org_job(request.job_id, current_user)
        if not await job_applied_collection.find_one({"job_id": request.job_id, "email": request.applicantEmail}, {"_id": 1}):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="This candidate has not applied to this job")
        _cur = await job_applied_collection.find_one({"job_id": request.job_id, "email": request.applicantEmail}, {"status": 1})
        if (_cur or {}).get("status") not in ("selected", "offer_sent"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="An offer can only be sent after the candidate is marked Selected.")
        if hasattr(request, "orgEmail"):
            request.orgEmail = get_org_email(current_user)
            _org_doc = await organization_data_collection.find_one({"email": request.orgEmail}, {"name": 1})
            if _org_doc and _org_doc.get("name"):
                request.orgName = _org_doc["name"]  # emails always show the real company name

        _offer_job_id, _offer_email = request.job_id, request.applicantEmail
        # Resolve template path: env OFFER_LETTER_TEMPLATE_PATH, else repo root, else backend/static/templates
        template_path = None
        env_path = os.getenv("OFFER_LETTER_TEMPLATE_PATH", "").strip()
        if env_path:
            p = Path(env_path)
            if not p.is_absolute():
                p = backend_dir / p
            if p.exists():
                template_path = p
        if template_path is None:
            template_path = backend_dir.parent / "Offer_Letter_Template.docx"
        if not template_path.exists():
            template_path = backend_dir / "static" / "templates" / "Offer_Letter_Template.docx"
        if not template_path.exists():
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Offer letter template not found. Set OFFER_LETTER_TEMPLATE_PATH or place Offer_Letter_Template.docx in project root or backend/static/templates/"
            )

        # Get job role from open, ongoing, or closed jobs
        job_details = await open_jobs_collection.find_one({"job_id": request.job_id})
        if job_details is None:
            job_details = await ongoing_jobs_collection.find_one({"job_id": request.job_id})
        if job_details is None:
            job_details = await closed_jobs_collection.find_one({"job_id": request.job_id})
        job_role = job_details.get("role", "the position") if job_details else "the position"

        # Map job_type to a human-friendly employment type, if available
        employment_type = ""
        job_type_raw = (job_details or {}).get("job_type", "")
        if job_type_raw:
            jt = str(job_type_raw).lower()
            if jt == "full_time":
                employment_type = "Full-Time"
            elif jt == "part_time":
                employment_type = "Part-Time"
            elif jt in ("contract", "contractor"):
                employment_type = "Contract"
            elif jt == "internship":
                employment_type = "Internship"
            else:
                employment_type = job_type_raw

        # Get organization profile data for address/phone/website/logo, if available
        org_data = await organization_data_collection.find_one({"email": request.orgEmail})

        # 1) Build DOCX from template
        docx_path = _build_offer_docx_from_template(
            template_path,
            request,
            job_role,
            org_data=org_data,
            employment_type=employment_type,
        )

        # 2) Convert DOCX -> PDF (best-effort)
        final_path = _convert_docx_to_pdf_safe(docx_path)
        ext = final_path.suffix.lower() or ".docx"
        content_type = "application/pdf" if ext == ".pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

        # 3) Upload file to S3 (offers/)
        with open(final_path, "rb") as f:
            file_bytes = f.read()
        try:
            file_path = upload_bytes_to_s3(
                file_bytes,
                key_prefix="offers",
                file_extension=ext,
                content_type=content_type,
            )
        except ValueError as e:
            print(f"❌ S3 not configured: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="File storage (S3) is not configured. Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, S3_BUCKET_NAME and AWS_REGION in .env."
            )

        # 4) Create webhook ID for offer response
        webhook_id = str(uuid.uuid4())
        frontend_url = get_frontend_base_url()
        form_link = f"{frontend_url}/offer-response?offer_id={webhook_id}"

        # Store offer webhook
        await offer_webhook_collection.update_many(
            {"job_id": _offer_job_id, "applicantEmail": _offer_email, "status": "pending"},
            {"$set": {"status": "superseded", "superseded_at": datetime.utcnow()}},
        )
        await offer_webhook_collection.insert_one({
            "webhook_id": webhook_id,
            "applicantEmail": request.applicantEmail,
            "applicantName": request.applicantName,
            "orgEmail": request.orgEmail,
            "orgName": request.orgName,
            "job_id": request.job_id,
            "offer_letter_path": file_path,
            "status": "pending",
            "created_at": datetime.utcnow()
        })

        # Update status to offer_sent
        await job_applied_collection.update_one(
            {"job_id": request.job_id, "email": request.applicantEmail},
            {
                "$set": {
                    "status": "offer_sent",
                    "updated_at": datetime.utcnow()
                }
            }
        )

        # Update status in job collections
        for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
            await collection.update_one(
                {
                    "job_id": request.job_id,
                    "applied_candidates.email": request.applicantEmail
                },
                {
                    "$set": {
                        "applied_candidates.$.status": "offer_sent",
                        "applied_candidates.$.updated_at": datetime.utcnow()
                    }
                }
            )

        # 5) Send email with offer letter attachment
        from services.email_service import send_offer_letter_email
        offer_local_path = _local_path_or_download_s3(static_dir, file_path)
        try:
            success = await send_offer_letter_email(
                applicant_email=request.applicantEmail,
                applicant_name=request.applicantName,
                org_name=request.orgName,
                job_role=job_role,
                offer_letter_path=offer_local_path or "",
                form_link=form_link
            )
        finally:
            if offer_local_path and is_s3_url(file_path) and offer_local_path.startswith(tempfile.gettempdir() or "/tmp"):
                try:
                    os.unlink(offer_local_path)
                except Exception:
                    pass

        return {
            "success": True,
            "message": "Offer letter sent successfully" if success else "Offer letter created, but email sending failed",
            "webhook_id": webhook_id,
            "email_sent": success
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error sending auto offer letter: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error sending offer letter: {str(e)}"
        )


class SubmitOfferResponseRequest(BaseModel):
    offer_id: str
    response: str  # "accept" or "reject"

@app.post("/api/submit-offer-response")
async def submit_offer_response(request: SubmitOfferResponseRequest):
    """
    Handle offer acceptance/rejection from candidate
    """
    try:
        # Find the webhook record
        webhook_record = await offer_webhook_collection.find_one({
            "webhook_id": request.offer_id
        })
        
        if not webhook_record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Invalid offer ID"
            )
        
        if webhook_record.get("status") == "superseded":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This offer has been replaced by a newer offer. Please use the link in the latest offer email."
            )
        # Check if already responded
        if webhook_record.get("status") != "pending":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Offer response has already been submitted"
            )
        if request.response not in ("accept", "reject"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Response must be accept or reject")

        job_id = webhook_record.get("job_id")
        applicant_email = webhook_record.get("applicantEmail")
        _cur = await job_applied_collection.find_one({"job_id": job_id, "email": applicant_email}, {"status": 1})
        if (_cur or {}).get("status") != "offer_sent":
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="This offer is no longer active.")

        # Update webhook status
        new_status = "accepted" if request.response == "accept" else "rejected"
        await offer_webhook_collection.update_one(
            {"webhook_id": request.offer_id},
            {
                "$set": {
                    "status": new_status,
                    "responded_at": datetime.utcnow()
                }
            }
        )
        
        # Update candidate status
        candidate_status = "offer_accepted" if request.response == "accept" else "rejected"
        await job_applied_collection.update_one(
            {"job_id": job_id, "email": applicant_email},
            {
                "$set": {
                    "status": candidate_status,
                    "updated_at": datetime.utcnow()
                }
            }
        )
        
        # Update status in job collections
        for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
            await collection.update_one(
                {
                    "job_id": job_id,
                    "applied_candidates.email": applicant_email
                },
                {
                    "$set": {
                        "applied_candidates.$.status": candidate_status,
                        "applied_candidates.$.updated_at": datetime.utcnow()
                    }
                }
            )
        
        return {
            "success": True,
            "message": f"Offer {new_status} successfully",
            "status": candidate_status
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error submitting offer response: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error submitting offer response: {str(e)}"
        )


# ==================== UTILITY ENDPOINTS ====================

@app.get("/")
async def root():
    return {
        "message": "PRISM API - Complete Backend",
        "version": "2.0.0",
        "status": "running",
        "endpoints": {
            "auth": {
                "signup": "POST /api/auth/signup",
                "verify_otp": "POST /api/auth/verify-otp",
                "login": "POST /api/auth/login",
                "logout": "POST /api/auth/logout",
                "forgot_password": "POST /api/auth/forgot-password",
                "reset_password": "POST /api/auth/reset-password",
                "refresh_token": "POST /api/auth/refresh-token"
            },
            "profile": {
                "create": "POST /api/user-profile (Protected)",
                "get": "GET /api/user-profile (Protected)"
            },
            "demo": {
                "request": "POST /api/demo-request"
            },
            "upload": {
                "file": "POST /api/upload"
            },
            "job_management": {
                "manage_status": "POST /api/admin/manage-job-status"
            }
        }
    }


@app.get("/health")
async def health_check():
    try:
        # Check DB connection
        await client.admin.command('ping')
        return {
            "status": "healthy",
            "database": "connected",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "database": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }


@app.post("/api/review-request")
async def create_review_request(
    data: Dict[str, Any] = Body(...),
    current_user: dict = Depends(get_current_user)
):
    """
    Create a decision review request and email a reviewer.
    """
    try:
        if current_user.get("user_type") != "organization":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organizations can request reviews"
            )

        job_id = data.get("job_id")
        applicant_email = data.get("applicant_email")
        applicant_name = data.get("applicant_name")
        reviewer_email = data.get("reviewer_email")
        resume_url = data.get("resume_url", "")
        additional_details = data.get("additional_details", "")

        if not (job_id and applicant_email and applicant_name and reviewer_email):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing required fields"
            )

        _review_job = await _require_org_job(job_id, current_user)
        _applied = await job_applied_collection.find_one({"job_id": job_id, "email": applicant_email}, {"resume_url": 1})
        if not _applied:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="This candidate has not applied to this job")
        resume_url = _applied.get("resume_url") or ""  # never trust a file link from the request

        review_id = str(uuid.uuid4())

        review_doc = {
            "review_id": review_id,
            "job_id": job_id,
            "applicant_email": applicant_email,
            "applicant_name": applicant_name,
            "reviewer_email": reviewer_email,
            "resume_url": resume_url,
            "additional_details": additional_details,
            "status": "pending",
            "created_at": datetime.utcnow()
        }

        await review_requests_collection.insert_one(review_doc)

        frontend_url = get_frontend_base_url()
        review_link = f"{frontend_url}/review-form?review_id={review_id}"

        # Resume link: S3 -> Object URL only; legacy /static/ -> backend base
        backend_base = os.getenv("BACKEND_URL", "http://localhost:5555")
        normalized_resume_url = (resume_url or "").lstrip("/static/")
        resume_link = (to_object_url(resume_url) if is_s3_url(resume_url) else (f"{backend_base}/static/{normalized_resume_url}" if normalized_resume_url else "")) if resume_url else "Not available"

        # Get resume file path for attachment (S3 only: download to temp)
        resume_file_path = None
        resume_file_name = None
        if resume_url:
            resume_file_path = _local_path_or_download_s3(static_dir, resume_url)
            if resume_file_path:
                file_ext = Path(resume_file_path).suffix if Path(resume_file_path).suffix else ".pdf"
                resume_file_name = f"{applicant_name.replace(' ', '_')}_Resume{file_ext}"
                print(f"✅ Resume file found for attachment: {resume_file_path}")
            else:
                print(f"⚠️ Resume file not found for: {resume_url}")

        # Create professional HTML email template
        from services.email_service import send_email_with_attachment
        from_email = os.getenv("FROM_EMAIL") or os.getenv("FROM_email")
        password = os.getenv("EMAIL_PASSWORD")
        
        from services.email_layout import render_email, paragraph, info_table, callout, link, esc, text_to_html, signature
        _role = (_review_job or {}).get("role") or "the open position"
        _company = ((_review_job or {}).get("company") or {}).get("name") or ""
        _org_doc = await organization_data_collection.find_one({"email": get_org_email(current_user)}, {"name": 1})
        if _org_doc and _org_doc.get("name"):
            _company = _org_doc["name"]
        _jd_url = (_review_job or {}).get("file_path") or ""
        _jd_link = (to_object_url(_jd_url) if is_s3_url(_jd_url) else "") if _jd_url else ""
        _jd_path = _local_path_or_download_s3(static_dir, _jd_url) if _jd_url else None
        _jd_name = f"Job_Description_{re.sub(r'[^A-Za-z0-9]+', '_', _role).strip('_') or 'Role'}{Path(_jd_path).suffix if _jd_path and Path(_jd_path).suffix else '.pdf'}"
        _rows = [("Role", esc(_role))]
        if _company:
            _rows.append(("Company", esc(_company)))
        if _jd_link:
            _rows.append(("Job description", link(_jd_link, "View job description")))
        _rows += [("Candidate", esc(applicant_name)), ("Email", link("mailto:" + applicant_email, applicant_email))]
        if resume_link and resume_link != "Not available":
            _rows.append(("Resume", link(resume_link, "View resume")))
        _body = (
            paragraph("Hello,")
            + paragraph(f"You have been asked to review a candidate for the <strong>{esc(_role)}</strong> role"
                        + (f" at <strong>{esc(_company)}</strong>" if _company else "")
                        + ". The resume and the job description are attached. Please review them and submit your decision.")
            + info_table(_rows)
            + (callout(text_to_html(additional_details), tone="info", title="Additional details") if additional_details else "")
            + signature("PRISM Recruiting Team")
        )
        html_body = render_email(
            title="Candidate review request",
            eyebrow="Your decision is needed",
            body_html=_body,
            button_text="Submit review decision",
            button_url=review_link,
            preheader=f"Please review {applicant_name} for {_role}",
            footer_note="You received this because a recruiter asked you to review a candidate on PRISM.",
        )
        
        # Build plain text email (avoiding backslashes in f-string expressions)
        additional_details_text = ""
        if additional_details:
            additional_details_text = f"\nAdditional Details:\n{additional_details}\n"
        
        plain_text = f"""Candidate Review Request

Hello,

You have been asked to review a candidate for the {_role} role{(" at " + _company) if _company else ""}.
Job description: {_jd_link or "attached"}

Candidate Information:
Name: {applicant_name}
Email: {applicant_email}
Resume: {resume_link}
{additional_details_text}Please submit your decision (Selected / Rejected / Interview) here:
{review_link}

Best regards,
PRISM Recruiting Team
"""
        
        if not from_email or not password:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Email service not configured"
            )
        
        _review_subject = f"Review Request - {applicant_name} for {_role}"
        _files = []
        if resume_file_path and resume_file_name:
            _files.append((resume_file_path, resume_file_name))
        if _jd_path:
            _files.append((_jd_path, _jd_name))
        # Send email with resume + job description attached when available
        if _files:
            try:
                from services.email_service import send_email_with_attachments
                email_sent = send_email_with_attachments(
                    to_email=reviewer_email,
                    subject=_review_subject,
                    html_content=html_body,
                    attachments=_files,
                )
            finally:
                _tmp = tempfile.gettempdir() or "/tmp"
                for _src, (_fp, _n) in zip(([resume_url] if resume_file_path and resume_file_name else []) + ([_jd_url] if _jd_path else []), _files):
                    if _src and is_s3_url(_src) and str(_fp).startswith(_tmp):
                        try:
                            os.unlink(_fp)
                        except Exception:
                            pass
        else:
            # Fallback to send_mail if no resume file
            from services.email_service import send_mail
            email_sent = send_mail(
                to_emails=reviewer_email,
                subject=_review_subject,
                message=plain_text,
                password=password,
                from_email=from_email,
                html_content=html_body
            )
        
        if not email_sent:
            print(f"⚠️ Warning: Failed to send review request email to {reviewer_email}")
        else:
            print(f"✅ Review request email sent successfully to {reviewer_email}")

        return {"success": True, "review_id": review_id}
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error creating review request: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.get("/api/review-request/{review_id}")
async def get_review_request(review_id: str):
    """
    Get review request data by review_id (public endpoint for reviewers)
    """
    try:
        review_doc = await review_requests_collection.find_one({"review_id": review_id})
        
        if not review_doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Review request not found"
            )
        
        # Check if already submitted
        if review_doc.get("status") != "pending":
            return {
                "success": True,
                "review_id": review_doc.get("review_id"),
                "applicant_name": review_doc.get("applicant_name"),
                "applicant_email": review_doc.get("applicant_email"),
                "resume_url": review_doc.get("resume_url", ""),
                "additional_details": review_doc.get("additional_details", ""),
                "status": review_doc.get("status"),
                "submitted_at": review_doc.get("submitted_at"),
                "already_submitted": True
            }
        
        return {
            "success": True,
            "review_id": review_doc.get("review_id"),
            "applicant_name": review_doc.get("applicant_name"),
            "applicant_email": review_doc.get("applicant_email"),
            "resume_url": review_doc.get("resume_url", ""),
            "additional_details": review_doc.get("additional_details", ""),
            "status": review_doc.get("status"),
            "already_submitted": False
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching review request: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/review-form/{review_id}")
async def submit_review_decision(
    review_id: str,
    body: Dict[str, Any] = Body(...)
):
    """
    Submit review decision (Selected / Rejected / Interview)
    Updates applicant status in job-applied and open-jobs collections
    """
    try:
        decision = body.get("decision")
        
        if decision not in ["selected", "rejected", "selected_for_interview"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid decision. Must be one of: selected, rejected, selected_for_interview"
            )
        
        # Find review request
        review_doc = await review_requests_collection.find_one({"review_id": review_id})
        
        if not review_doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Review request not found"
            )
        
        # Check if already submitted
        if review_doc.get("status") != "pending":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Review decision has already been submitted"
            )
        
        job_id = review_doc.get("job_id")
        applicant_email = review_doc.get("applicant_email")
        
        # Update review request status
        await review_requests_collection.update_one(
            {"review_id": review_id},
            {
                "$set": {
                    "status": decision,
                    "submitted_at": datetime.utcnow()
                }
            }
        )
        
        # Update applicant status in job-applied collection
        await job_applied_collection.update_one(
            {"job_id": job_id, "email": applicant_email},
            {"$set": {"status": decision}}
        )
        
        # Update applicant status in open-jobs collection (applied_candidates array)
        await open_jobs_collection.update_one(
            {"job_id": job_id, "applied_candidates.email": applicant_email},
            {"$set": {"applied_candidates.$.status": decision}}
        )
        
        print(f"✅ Review decision submitted: {decision} for {applicant_email} (job: {job_id})")
        
        return {
            "success": True,
            "message": "Review decision submitted successfully",
            "decision": decision
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error submitting review decision: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# ============================================================================
# AI INTERVIEW ENDPOINTS
# ============================================================================

from fastapi import WebSocket, WebSocketDisconnect

class StartAIInterviewRequest(BaseModel):
    token: Optional[str] = None          # new links: /ai-interview?token=<invite id>
    job_id: Optional[str] = None         # legacy links only (sent before tokens existed)
    email: Optional[str] = None


async def _resolve_ai_interview_invite(token: Optional[str], job_id: Optional[str], email: Optional[str]) -> dict:
    """Return the AI-interview invite (interview_webhooks doc) or raise 4xx."""
    if token:
        invite = await interview_webhook_collection.find_one({"webhook_id": token, "is_ai_interview": True})
        if not invite:
            raise HTTPException(status_code=404, detail="This interview link is invalid. Please use the link from your invitation email.")
        if invite.get("status") == "cancelled":
            raise HTTPException(status_code=410, detail="This interview link was replaced by a newer invitation. Please use the link from your latest email.")
        return invite
    # Legacy link (job_id + email). Only allowed for invites created before secure tokens existed.
    if not job_id or not email:
        raise HTTPException(status_code=400, detail="This interview link is incomplete. Please use the link from your invitation email.")
    invite = await interview_webhook_collection.find_one(
        {"applicantEmail": email, "job_id": job_id, "is_ai_interview": True, "status": {"$nin": ["cancelled"]}},
        sort=[("created_at", -1)],
    )
    if not invite or invite.get("token_required"):
        raise HTTPException(status_code=403, detail="This interview link is not valid. Please use the link from your latest invitation email.")
    return invite


async def _notify_candidate_for_job(job_id: str, email: str, event: str, round_name: str = "", name: str = "") -> None:
    """Email the candidate about a status change (background, never fails the request)."""
    from services.candidate_notifications import notify_candidate_background
    job = await _find_job_any_state(job_id) or {}
    applied = await job_applied_collection.find_one({"job_id": job_id, "email": email}, {"name": 1, "track_token": 1})
    if not name:
        name = (applied or {}).get("name", "")
    notify_candidate_background(
        email, event, name=name, role=job.get("role", ""),
        company=(job.get("company") or {}).get("name", ""), round_name=round_name or "",
        track_url=_track_url((applied or {}).get("track_token")),
    )


def _track_url(token: Optional[str]) -> str:
    if not token:
        return ""
    return f"{get_frontend_base_url().rstrip('/')}/track/{token}"


async def _find_job_any_state(job_id: str) -> Optional[dict]:
    for collection in [open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection]:
        job = await collection.find_one({"job_id": job_id})
        if job:
            return job
    return None


def _job_fallback_text(job: dict) -> str:
    pkg_min = job.get("job_package_lpa_min")
    pkg_max = job.get("job_package_lpa_max")
    if pkg_min is not None and pkg_max is not None and pkg_min != pkg_max:
        pkg_str = f"{pkg_min} - {pkg_max} LPA"
    else:
        pkg_str = f"{job.get('job_package_lpa', 'Info not given')} LPA"
    return (
        f"Job Role: {job.get('role', 'Info not given')}\n"
        f"Location: {job.get('location', 'Info not given')}\n"
        f"Job Type: {job.get('job_type', 'Info not given')}\n"
        f"Package: {pkg_str}\n"
        f"Notes: {job.get('notes', 'Info not given')}"
    )


async def _load_ai_interview_context(job_id: str, email: str) -> dict:
    """JD text, resume text and names used to build the interviewer prompt."""
    job = await _find_job_any_state(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    applicant = await job_applied_collection.find_one({"job_id": job_id, "email": email})
    if not applicant:
        raise HTTPException(status_code=404, detail="Applicant not found for this job")

    jd_text = await asyncio.to_thread(_read_text_from_static_file_or_s3, static_dir, job.get("file_path", "")) or ""
    if not jd_text:
        jd_text = _job_fallback_text(job)

    resume_text = await asyncio.to_thread(_read_text_from_static_file_or_s3, static_dir, applicant.get("resume_url", "")) or ""
    if not resume_text:
        profile = await user_data_collection.find_one({"user_email": email})
        if profile:
            resume_text = await asyncio.to_thread(
                _read_text_from_static_file_or_s3, static_dir,
                profile.get("resumeUrl") or profile.get("resume_url") or ""
            ) or ""
    return {
        "job": job,
        "applicant": applicant,
        "jd_text": jd_text,
        "resume_text": resume_text,
        "role": job.get("role", ""),
        "company": (job.get("company") or {}).get("name", ""),
        "candidate_name": applicant.get("name", ""),
    }


@app.post("/api/ai-interview/start")
async def start_ai_interview(request: StartAIInterviewRequest):
    """
    Open (or resume) an AI interview session for the invited candidate.
    Returns a secret session_id used by the following calls.
    """
    from services.realtime_interview import normalize_interview_settings
    try:
        invite = await _resolve_ai_interview_invite(request.token, request.job_id, request.email)
        job_id = invite["job_id"]
        email = invite["applicantEmail"]

        existing_completed = await interview_feedback_collection.find_one({
            "applicant_email": email, "job_id": job_id, "type": "ai_interview", "status": "completed"
        })
        if existing_completed:
            raise HTTPException(status_code=400, detail="Interview already completed. This link can only be used once.")

        job = await _find_job_any_state(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        applicant = await job_applied_collection.find_one({"job_id": job_id, "email": email})
        if not applicant:
            raise HTTPException(status_code=404, detail="Applicant not found for this job")
        if applicant.get("status") in _CLOSED_CANDIDATE_STATUSES:
            raise HTTPException(status_code=410, detail="This interview link is no longer active.")

        settings = normalize_interview_settings(invite.get("ai_interview_settings") or job.get("ai_interview_settings"))
        ist_now = datetime.utcnow() + timedelta(hours=5, minutes=30)

        # Resume an unfinished session (internet dropped / page refreshed) instead of starting over
        open_session = await interview_feedback_collection.find_one(
            {"job_id": job_id, "applicant_email": email, "type": "ai_interview",
             "status": {"$in": ["incomplete", "in_progress"]}},
            sort=[("started_at", -1)],
        )
        resume_window = timedelta(minutes=settings["duration_minutes"] + 30)
        if open_session and isinstance(open_session.get("started_at"), datetime) and ist_now - open_session["started_at"] < resume_window:
            session_id = open_session["feedback_id"]
            resumed = len(open_session.get("transcript") or []) > 0
            started_at = open_session["started_at"]
            settings = normalize_interview_settings(open_session.get("interview_settings") or settings)
        else:
            # This invite already had a real interview (the candidate talked to the AI) and its time is over:
            # do not open a new paid session. HR can send a new AI invite if a retry is wanted.
            _used = await interview_feedback_collection.find_one(
                {"invite_token": invite.get("webhook_id"), "type": "ai_interview", "connect_count": {"$gt": 0}}, {"_id": 1})
            if _used:
                raise HTTPException(status_code=410, detail="The time for this interview link has ended. Please contact the recruiter if you need another attempt.")
            # A session that was opened but never connected (e.g. the mic check failed): reuse it, restart the clock
            _unused = await interview_feedback_collection.find_one(
                {"invite_token": invite.get("webhook_id"), "type": "ai_interview", "status": {"$in": ["incomplete", "in_progress"]}},
                sort=[("started_at", -1)])
            if _unused:
                await interview_feedback_collection.update_one({"_id": _unused["_id"]}, {"$set": {"started_at": ist_now, "interview_settings": settings}})
                return {
                    "success": True, "session_id": _unused["feedback_id"], "resumed": False,
                    "candidate_name": applicant.get("name", ""), "role": job.get("role", ""),
                    "company": (job.get("company") or {}).get("name", ""),
                    "round": invite.get("round") or "Initial Screening Round",
                    "duration_minutes": settings["duration_minutes"], "remaining_seconds": int(settings["duration_minutes"] * 60),
                }
            session_id = str(uuid.uuid4())
            resumed = False
            started_at = ist_now
            await interview_feedback_collection.insert_one({
                "feedback_id": session_id,
                "session_id": session_id,
                "invite_token": invite.get("webhook_id"),
                "job_id": job_id,
                "applicant_email": email,
                "applicant_name": applicant.get("name", ""),
                "round": invite.get("round") or "Initial Screening Round",
                "type": "ai_interview",
                "transport": "webrtc",
                "interview_settings": settings,
                "transcript": [],
                "recording_path": "",
                "connect_count": 0,
                "started_at": ist_now,  # IST
                "status": "incomplete",
            })

        elapsed = (ist_now - started_at).total_seconds()
        remaining = max(60, int(settings["duration_minutes"] * 60 - elapsed))
        return {
            "success": True,
            "session_id": session_id,
            "resumed": resumed,
            "candidate_name": applicant.get("name", ""),
            "role": job.get("role", ""),
            "company": (job.get("company") or {}).get("name", ""),
            "round": invite.get("round") or "Initial Screening Round",
            "duration_minutes": settings["duration_minutes"],
            "remaining_seconds": remaining,
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error starting AI interview: {e}")
        raise HTTPException(status_code=500, detail="Could not start the interview. Please try again.")


async def _interview_instructions_for(feedback: dict) -> str:
    """Exact instructions the voice AI gets: company settings + JD + resume (+ conversation so far on reconnect)."""
    from services.realtime_interview import build_interview_instructions
    ctx = await _load_ai_interview_context(feedback["job_id"], feedback["applicant_email"])
    return build_interview_instructions(
        jd_text=ctx["jd_text"],
        resume_text=ctx["resume_text"],
        settings=feedback.get("interview_settings"),
        candidate_name=ctx["candidate_name"],
        role_name=ctx["role"],
        company_name=ctx["company"],
        round_name=feedback.get("round", ""),
        previous_transcript=feedback.get("transcript") or None,
    )


class RTCConnectRequest(BaseModel):
    session_id: str
    sdp: str


MAX_AI_INTERVIEW_CONNECTS = 6


@app.post("/api/ai-interview/rtc-connect")
async def ai_interview_rtc_connect(request: RTCConnectRequest):
    """
    WebRTC signaling: forward the browser's SDP offer to OpenAI Realtime and return the answer.
    Audio then flows directly browser <-> OpenAI. A server-side listener saves the transcript.
    """
    from services.realtime_interview import (
        build_interview_instructions, build_session_config, create_call,
        start_sideband_monitor, RealtimeCallError,
    )
    feedback = await interview_feedback_collection.find_one({"feedback_id": request.session_id, "type": "ai_interview"})
    if not feedback:
        raise HTTPException(status_code=404, detail="Interview session not found")
    if feedback.get("status") == "completed":
        raise HTTPException(status_code=400, detail="Interview already completed")
    if int(feedback.get("connect_count") or 0) >= MAX_AI_INTERVIEW_CONNECTS:
        raise HTTPException(status_code=429, detail="Too many reconnect attempts. Please contact the recruiter.")
    if not request.sdp or "v=0" not in request.sdp:
        raise HTTPException(status_code=400, detail="Invalid connection offer")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="AI interview service is not configured. Please contact the recruiter.")

    instructions = await _interview_instructions_for(feedback)
    _previous_call = feedback.get("call_id")
    if _previous_call:
        try:
            from services.realtime_interview import hangup_call
            await hangup_call(api_key, _previous_call)
        except Exception as _e:
            print(f"[rtc-connect] could not end previous call {_previous_call}: {_e}")
    try:
        answer_sdp, call_id = await create_call(api_key, request.sdp, build_session_config(instructions))
    except RealtimeCallError as e:
        raise HTTPException(status_code=e.status_code, detail="Could not connect to the AI interviewer. Please try again.")

    await interview_feedback_collection.update_one(
        {"feedback_id": request.session_id},
        {"$set": {"status": "in_progress", "call_id": call_id, "updated_at": datetime.utcnow()},
         "$inc": {"connect_count": 1},
         "$push": {"call_ids": call_id}},
    )
    if call_id:
        from services.realtime_interview import normalize_interview_settings
        _s = normalize_interview_settings(feedback.get("interview_settings"))
        _started = feedback.get("started_at")
        _elapsed = ((datetime.utcnow() + timedelta(hours=5, minutes=30)) - _started).total_seconds() if isinstance(_started, datetime) else 0
        # hard stop: the time limit + 2 minutes grace, counted from the interview start
        _max_seconds = max(120, int(_s["duration_minutes"] * 60 + 120 - _elapsed))
        start_sideband_monitor(api_key, call_id, request.session_id, interview_feedback_collection, max_seconds=_max_seconds)
    else:
        print(f"⚠️ No call_id from OpenAI for session {request.session_id}; transcript will not be saved")
    return {"sdp": answer_sdp}


class SaveCalibrationRequest(BaseModel):
    """Request body for saving calibration images before AI interview."""
    session_id: str
    images: List[str]  # base64 data URLs (data:image/jpeg;base64,...)


@app.post("/api/ai-interview/save-calibration")
async def save_ai_interview_calibration(request: SaveCalibrationRequest):
    """
    Save calibration images (4 poses for face/eye tracking) before interview.
    Used to calibrate scores when reviewing the recording.
    """
    try:
        feedback = await interview_feedback_collection.find_one({
            "$or": [
                {"feedback_id": request.session_id},
                {"session_id": request.session_id}
            ]
        })
        if not feedback:
            print(f"❌ [SAVE-CALIBRATION] Session not found: session_id={request.session_id}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Interview session not found"
            )
        if len(request.images) != 4:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Exactly 4 calibration images are required"
            )

        job_id = feedback.get("job_id", "")
        email = feedback.get("applicant_email", "").replace("@", "_at_")
        calib_paths = []

        for i, data_url in enumerate(request.images):
            if "," in data_url:
                b64 = data_url.split(",", 1)[1]
            else:
                b64 = data_url
            try:
                content = base64.b64decode(b64)
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid base64 in image {i + 1}: {str(e)}"
                )
            try:
                path = upload_bytes_to_s3(
                    content,
                    key_prefix=f"interviews/{job_id}/{email}/calibration",
                    file_extension=f"_{i}.jpg",
                    content_type="image/jpeg",
                )
                calib_paths.append(path)
            except ValueError as e:
                print(f"❌ S3 not configured: {e}")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="File storage (S3) is not configured."
                )

        from datetime import timedelta
        ist_now = datetime.utcnow() + timedelta(hours=5, minutes=30)
        await interview_feedback_collection.update_one(
            {"feedback_id": request.session_id},
            {"$set": {"calibration_images": calib_paths, "updated_at": ist_now}}
        )
        print(f"✅ Calibration images saved for session {request.session_id}")
        return {"success": True, "count": len(calib_paths)}
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error saving calibration: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/ai-interview/save-recording")
async def save_ai_interview_recording(
    session_id: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Save AI interview recording (WebM file).
    """
    try:
        # Get interview feedback record
        feedback = await interview_feedback_collection.find_one({"feedback_id": session_id})
        
        if not feedback:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Interview session not found"
            )
        
        job_id = feedback.get("job_id")
        email = feedback.get("applicant_email")
        email_safe = email.replace("@", "_at_")
        content = await file.read()
        filename = f"interview_{session_id}.webm"
        try:
            relative_path = upload_bytes_to_s3(
                content,
                key_prefix=f"interviews/{job_id}/{email_safe}",
                file_extension=".webm",
                content_type="video/webm",
            )
        except ValueError as e:
            print(f"❌ S3 not configured: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="File storage (S3) is not configured. Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, S3_BUCKET_NAME and AWS_REGION in .env."
            )
        
        # Get IST time (UTC + 5:30)
        from datetime import timedelta
        ist_now = datetime.utcnow() + timedelta(hours=5, minutes=30)
        
        await interview_feedback_collection.update_one(
            {"feedback_id": session_id},
            {
                "$set": {
                    "recording_path": relative_path,
                    "updated_at": ist_now  # Store in IST
                }
            }
        )
        
        print(f"✅ AI interview recording saved: {relative_path}")
        
        return {
            "success": True,
            "recording_path": relative_path,
            "filename": filename
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error saving AI interview recording: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/ai-interview/save-camera-recording")
async def save_ai_interview_camera_recording(
    session_id: str = Form(...),
    file: UploadFile = File(...),
    live_tracked: str = Form(default="false"),
):
    """
    Save AI interview camera recording (WebM) for face/eye tracking.
    """
    try:
        feedback = await interview_feedback_collection.find_one({"feedback_id": session_id})
        if not feedback:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Interview session not found"
            )
        job_id = feedback.get("job_id")
        email = feedback.get("applicant_email")
        email_safe = email.replace("@", "_at_")
        content = await file.read()
        try:
            camera_path = upload_bytes_to_s3(
                content,
                key_prefix=f"interviews/{job_id}/{email_safe}/camera",
                file_extension=".webm",
                content_type="video/webm",
            )
        except ValueError as e:
            print(f"❌ S3 not configured: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="File storage (S3) is not configured."
            )
        from datetime import timedelta
        ist_now = datetime.utcnow() + timedelta(hours=5, minutes=30)
        update_fields = {"camera_recording_path": camera_path, "updated_at": ist_now}
        if live_tracked.lower() in ("true", "1", "yes"):
            update_fields["camera_live_tracked"] = True
        await interview_feedback_collection.update_one(
            {"feedback_id": session_id},
            {"$set": update_fields}
        )
        print(f"✅ AI interview camera recording saved: {camera_path}")
        return {"success": True, "camera_recording_path": camera_path}
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error saving camera recording: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


async def _run_face_eye_analysis(session_id: str, camera_url: str, calibration_urls: list, live_tracked: bool = False):
    """
    Background task: download camera video, run face/eye tracking, store metrics.
    If live_tracked=True, camera already has overlay from browser; only compute metrics, don't re-annotate.
    """
    print(f"[FACE_EYE] 🔄 Starting face/eye analysis for session {session_id} (live_tracked={live_tracked})")
    try:
        if not camera_url:
            print(f"[FACE_EYE] ⚠️ No camera_url provided, skipping")
            return
        print(f"[FACE_EYE] 📥 Downloading camera video from S3...")
        video_bytes = download_from_s3_url(camera_url)
        if not video_bytes:
            print(f"[FACE_EYE] ⚠️ Could not download camera video for {session_id}")
            return
        print(f"[FACE_EYE] 📥 Video downloaded ({len(video_bytes)} bytes), saving to temp file...")
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
            f.write(video_bytes)
            tmp_path = f.name
        print(f"[FACE_EYE] 📁 Temp video path: {tmp_path}")
        try:
            calib_count = len(calibration_urls) if calibration_urls else 0
            produce_annotated = not live_tracked
            print(f"[FACE_EYE] 🎬 Calling process_video (calibration: {calib_count}, produce_annotated={produce_annotated})...")
            metrics = await asyncio.to_thread(
                face_eye_process_video,
                tmp_path,
                calibration_image_urls=calibration_urls or None,
                download_fn=download_from_s3_url,
                produce_annotated_video=produce_annotated,
            )
            print(f"[FACE_EYE] 📊 process_video returned: error={metrics.get('error')}, score={metrics.get('score')}")
            if metrics.get("error"):
                print(f"[FACE_EYE] ⚠️ Face/eye analysis error for {session_id}: {metrics.get('error')}")
                return
            full_log = metrics.get("full_log")
            if full_log:
                try:
                    log_url = upload_bytes_to_s3(
                        full_log.encode("utf-8"),
                        key_prefix=f"interviews/{session_id}/face_eye",
                        file_extension=".txt",
                        content_type="text/plain",
                    )
                    metrics["full_log_file_url"] = log_url
                    print(f"[FACE_EYE] 📄 Full log saved to S3: {log_url}")
                except Exception as e:
                    print(f"[FACE_EYE] ⚠️ Failed to upload full log to S3: {e}")

            annotated_path = metrics.pop("annotated_video_path", None)
            annotated_url = None
            if live_tracked:
                pass
            elif annotated_path and os.path.exists(annotated_path):
                try:
                    annotated_url = upload_file_to_s3(
                        annotated_path,
                        key_prefix=f"interviews/{session_id}/face_eye",
                        file_extension=".mp4",
                        content_type="video/mp4",
                    )
                    metrics["annotated_video_url"] = annotated_url
                    print(f"[FACE_EYE] 🎬 Annotated video saved to S3: {annotated_url}")
                except Exception as e:
                    print(f"[FACE_EYE] ⚠️ Failed to upload annotated video to S3: {e}")
                finally:
                    try:
                        os.unlink(annotated_path)
                    except Exception:
                        pass

            camera_url = camera_url.strip() if camera_url else ""
            if not live_tracked and annotated_url and camera_url and is_s3_url(camera_url):
                deleted = delete_from_s3_url(camera_url)
                if deleted:
                    print(f"[FACE_EYE] 🗑️ Deleted raw camera video from S3")
                else:
                    print(f"[FACE_EYE] ⚠️ Could not delete raw camera video")

            update_doc = {"face_eye_metrics": metrics}
            if annotated_url:
                update_doc["camera_recording_path"] = annotated_url
            print(f"[FACE_EYE] 💾 Storing face_eye_metrics in MongoDB...")
            await interview_feedback_collection.update_one(
                {"feedback_id": session_id},
                {"$set": update_doc}
            )
            print(f"[FACE_EYE] ✅ Face/eye metrics stored for {session_id}: score={metrics.get('score')}")
        finally:
            try:
                os.unlink(tmp_path)
                print(f"[FACE_EYE] 🗑️ Temp file cleaned up")
            except Exception as ex:
                print(f"[FACE_EYE] ⚠️ Failed to delete temp file: {ex}")
    except Exception as e:
        print(f"[FACE_EYE] ❌ Face/eye analysis failed for {session_id}: {e}")
        import traceback
        traceback.print_exc()


@app.post("/api/ai-interview/complete")
async def complete_ai_interview(
    background_tasks: BackgroundTasks,
    session_id: str = Body(...),
    job_id: Optional[str] = Body(None),
    email: Optional[str] = Body(None),
):
    """
    Mark AI interview as complete.
    Move round to previous_rounds and update candidate status.
    The secret session_id identifies the interview; job_id/email (if sent) must match it.
    """
    try:
        ist_now = datetime.utcnow() + timedelta(hours=5, minutes=30)

        feedback = await interview_feedback_collection.find_one({"feedback_id": session_id, "type": "ai_interview"})
        if not feedback:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Interview feedback not found")
        if (job_id and job_id != feedback.get("job_id")) or (email and email.lower() != str(feedback.get("applicant_email", "")).lower()):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Session does not match this interview")
        if feedback.get("status") == "completed":
            return {"success": True, "message": "Interview already completed"}
        job_id = feedback.get("job_id")
        email = feedback.get("applicant_email")

        # Atomic: only the first "complete" call (auto-end, button, second tab) does the work
        _done = await interview_feedback_collection.update_one(
            {"feedback_id": session_id, "status": {"$ne": "completed"}},
            {"$set": {"status": "completed", "completed_at": ist_now}}  # IST
        )
        if _done.modified_count == 0:
            return {"success": True, "message": "Interview already completed"}
        feedback = await interview_feedback_collection.find_one({"feedback_id": session_id})
        round_name = feedback.get("round", "Initial Screening Round")
        recording_path = feedback.get("recording_path", "")
        applicant_name = feedback.get("applicant_name", "Unknown")
        
        # Get started and completed timestamps
        started_at = feedback.get("started_at", datetime.utcnow())
        completed_at = feedback.get("completed_at", datetime.utcnow())
        
        # Convert UTC to IST (UTC + 5:30)
        pass  # timedelta imported at module level
        if isinstance(started_at, datetime):
            ist_time = started_at  # already stored in IST at start
        else:
            ist_time = datetime.utcnow() + timedelta(hours=5, minutes=30)
        
        # Format date and time (12-hour format with AM/PM in IST - Hyderabad time)
        interview_date = ist_time.strftime("%Y-%m-%d")
        interview_time = ist_time.strftime("%I:%M %p")  # 12-hour format like "4:50 PM"
        
        # Create round entry for previous_rounds (without attended/outcome for AI interviews)
        round_entry = {
            "round": round_name,
            "type": "ai_interview",
            "feedback_id": session_id,
            "interview_date": interview_date,
            "interview_time": interview_time,
            "completed_at": completed_at,
            "status": "completed",
            "recording_path": recording_path  # Include video path
        }
        
        # Update job_applied: move to previous_rounds and update status
        await job_applied_collection.update_one(
            {"job_id": job_id, "email": email},
            {"$push": {"previous_rounds": round_entry}},
        )
        await job_applied_collection.update_one(
            {"job_id": job_id, "email": email, "status": {"$nin": list(_CLOSED_CANDIDATE_STATUSES)}},
            {
                "$set": {
                    "status": "selected_for_interview",  # Ready for next round
                    "updated_at": datetime.utcnow()
                }
            }
        )
        
        # Update webhook status if exists
        await interview_webhook_collection.update_many(
            {
                "applicantEmail": email,
                "job_id": job_id,
                "is_ai_interview": True,
                "status": {"$ne": "completed"}
            },
            {
                "$set": {
                    "status": "completed",
                    "completed_at": datetime.utcnow()
                }
            }
        )
        
        await _notify_candidate_for_job(job_id, email, "ai_interview_received", round_name=round_name,
                                        name=feedback.get("applicant_name", ""))

        # Hang up the call, wait for the last transcript lines, score it, run the face check:
        # all in the background so the candidate's page finishes immediately.
        asyncio.create_task(_post_interview_processing(session_id))
        print(f"✅ AI interview completed: {session_id} for {email} (job: {job_id})")
        
        return {
            "success": True,
            "message": "AI interview completed successfully"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error completing AI interview: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


async def _post_interview_processing(session_id: str) -> None:
    """After an AI interview: end the call, let the last transcript lines land, AI-score it, face check."""
    try:
        fb = await interview_feedback_collection.find_one({"feedback_id": session_id})
        if not fb:
            return
        if fb.get("call_id"):
            from services.realtime_interview import hangup_call, stop_sideband_monitor
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                await hangup_call(api_key, fb["call_id"])
            await asyncio.sleep(4)  # last transcription events arrive on the server-side listener
            stop_sideband_monitor(session_id)
        fb = await interview_feedback_collection.find_one({"feedback_id": session_id})
        job = await _find_job_any_state(fb.get("job_id")) or {}
        jd_text = await asyncio.to_thread(_read_text_from_static_file_or_s3, static_dir, job.get("file_path", "")) or ""
        if not jd_text and job:
            jd_text = _job_fallback_text(job)
        transcript = fb.get("transcript") or []
        backup = fb.get("client_transcript") or []
        if not _has_answers(transcript) and _has_answers(backup):
            # server-side listener missed it (network issue) -> use the browser's copy so nothing is lost
            transcript = backup
            await interview_feedback_collection.update_one(
                {"feedback_id": session_id}, {"$set": {"transcript": backup, "transcript_source": "browser_backup"}})
        llm_eval = await _evaluate_ai_interview_with_llm(jd_text, transcript)
        if llm_eval:
            await interview_feedback_collection.update_one({"feedback_id": session_id}, {"$set": {"llm_evaluation": llm_eval}})
        else:
            note = ("No answers were captured for this interview - please review the recording."
                    if not any((m.get("role") == "user" and (m.get("text") or "").strip()) for m in transcript)
                    else "AI scoring was not available (AI service down) - please review the transcript and recording.")
            await interview_feedback_collection.update_one({"feedback_id": session_id}, {"$set": {"evaluation_note": note}})
        await _maybe_run_face_check(session_id)
    except Exception as e:
        print(f"[post-interview] {session_id}: {e}")


class ClientTranscriptRequest(BaseModel):
    session_id: str
    lines: List[Dict[str, Any]]


@app.post("/api/ai-interview/client-transcript")
async def save_client_transcript(request: ClientTranscriptRequest):
    """Backup copy of the transcript as the candidate's browser saw it (used only if the server copy is missing)."""
    fb = await interview_feedback_collection.find_one({"feedback_id": request.session_id, "type": "ai_interview"}, {"_id": 1})
    if not fb:
        raise HTTPException(status_code=404, detail="Interview session not found")
    clean = []
    for m in request.lines[:400]:
        role = m.get("role")
        text = " ".join(str(m.get("text") or "").split())[:4000]
        if role in ("user", "assistant") and text:
            clean.append({"role": role, "text": text, "timestamp": str(m.get("timestamp") or "")[:40]})
    await interview_feedback_collection.update_one({"feedback_id": request.session_id},
                                                   {"$set": {"client_transcript": clean, "client_transcript_at": datetime.utcnow()}})
    return {"success": True, "saved": len(clean)}


def _has_answers(transcript: list) -> bool:
    return any(m.get("role") == "user" and (m.get("text") or "").strip() for m in transcript or [])


async def _maybe_run_face_check(session_id: str) -> None:
    """Face/eye check needs the finished camera recording; runs once, whichever finishes last."""
    fb = await interview_feedback_collection.find_one({"feedback_id": session_id})
    if not fb or fb.get("status") != "completed" or not fb.get("camera_recording_path") or fb.get("face_check_started"):
        return
    res = await interview_feedback_collection.update_one(
        {"feedback_id": session_id, "face_check_started": {"$ne": True}}, {"$set": {"face_check_started": True}})
    if res.modified_count:
        asyncio.create_task(_run_face_eye_analysis(session_id, fb["camera_recording_path"],
                                                   fb.get("calibration_images", []), fb.get("camera_live_tracked", False)))


# ---------------- Recording upload in pieces (safe even if the tab is closed right after) ----------------
RECORDING_PARTS_DIR = backend_dir / "recording_parts"
_RECORDING_KINDS = {"main": ("recording_path", ""), "camera": ("camera_recording_path", "/camera")}
MAX_PART_BYTES = 40 * 1024 * 1024
_finalize_locks: Dict[str, asyncio.Lock] = {}


@app.post("/api/ai-interview/recording-chunk")
async def upload_recording_chunk(
    session_id: str = Form(...),
    kind: str = Form(...),
    index: int = Form(...),
    final: str = Form("false"),
    file: UploadFile = File(...),
):
    """Browser sends the recording every ~15 s while the interview runs; the last piece has final=true."""
    if kind not in _RECORDING_KINDS or not (0 <= index <= 5000):
        raise HTTPException(status_code=400, detail="Invalid recording piece")
    fb = await interview_feedback_collection.find_one({"feedback_id": session_id, "type": "ai_interview"}, {"_id": 1})
    if not fb:
        raise HTTPException(status_code=404, detail="Interview session not found")
    data = await file.read()
    if len(data) > MAX_PART_BYTES:
        raise HTTPException(status_code=413, detail="Recording piece too large")
    folder = RECORDING_PARTS_DIR / session_id / kind
    folder.mkdir(parents=True, exist_ok=True)
    if data:
        (folder / f"{index:06d}.part").write_bytes(data)
    if final.lower() in ("1", "true", "yes"):
        (folder / "FINAL").write_text(str(index))
        asyncio.create_task(_finalize_recording(session_id, kind))
    return {"success": True, "received": index}


async def _finalize_recording(session_id: str, kind: str) -> bool:
    """Join the pieces in order, upload to S3 (with retries), save the link, clean up."""
    lock = _finalize_locks.setdefault(f"{session_id}:{kind}", asyncio.Lock())
    async with lock:
        folder = RECORDING_PARTS_DIR / session_id / kind
        parts = sorted(folder.glob("*.part")) if folder.exists() else []
        if not parts:
            return False
        fb = await interview_feedback_collection.find_one({"feedback_id": session_id})
        if not fb:
            return False
        data = b"".join(p.read_bytes() for p in parts)
        field, sub = _RECORDING_KINDS[kind]
        email_safe = str(fb.get("applicant_email", "")).replace("@", "_at_")
        url = None
        for attempt in range(4):
            try:
                url = await asyncio.to_thread(upload_bytes_to_s3, data, f"interviews/{fb.get('job_id')}/{email_safe}{sub}",
                                              ".webm", "video/webm")
                break
            except Exception as e:
                print(f"[recording] upload attempt {attempt + 1} failed for {session_id}/{kind}: {e}")
                await asyncio.sleep([2, 5, 15, 30][attempt])
        if not url:
            return False  # pieces stay on disk; the sweeper retries later
        await interview_feedback_collection.update_one(
            {"feedback_id": session_id},
            {"$set": {field: url, f"{field}_bytes": len(data), f"{field}_parts": len(parts), "updated_at": datetime.utcnow()}})
        if kind == "main":
            await job_applied_collection.update_one(
                {"job_id": fb.get("job_id"), "email": fb.get("applicant_email")},
                {"$set": {"previous_rounds.$[r].recording_path": url}},
                array_filters=[{"r.feedback_id": session_id}])
        shutil.rmtree(folder, ignore_errors=True)
        print(f"[recording] {session_id}/{kind}: {len(parts)} pieces, {len(data)} bytes -> S3")
    if kind == "camera":
        await _maybe_run_face_check(session_id)
    return True


async def _recording_sweeper() -> None:
    """Finish uploads whose 'final' piece never came (tab closed, network lost): after 10 quiet minutes."""
    while True:
        try:
            if RECORDING_PARTS_DIR.exists():
                for sess in RECORDING_PARTS_DIR.iterdir():
                    for kind_dir in (sess.iterdir() if sess.is_dir() else []):
                        files = list(kind_dir.glob("*"))
                        newest = max((f.stat().st_mtime for f in files), default=0)
                        idle = int(os.getenv("RECORDING_SWEEP_IDLE_SECONDS", "600"))
                        if files and (_time.time() - newest > idle or (kind_dir / "FINAL").exists() and _time.time() - newest > min(idle, 120)):
                            await _finalize_recording(sess.name, kind_dir.name)
        except Exception as e:
            print(f"[recording] sweeper error: {e}")
        await asyncio.sleep(int(os.getenv("RECORDING_SWEEP_INTERVAL_SECONDS", "120")))


@app.get("/api/interview-feedback/{feedback_id}")
async def get_interview_feedback(
    feedback_id: str,
    current_user: dict = Depends(get_current_user)
):
    """
    Get interview feedback by feedback_id (for viewing AI interview transcripts).
    """
    try:
        feedback = await interview_feedback_collection.find_one({"feedback_id": feedback_id})
        
        if not feedback:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Interview feedback not found"
            )
        
        # Only the company that owns the job may see transcripts / scores
        await _require_org_job(feedback.get("job_id"), current_user)
        # Convert ObjectId to string for JSON serialization
        if '_id' in feedback:
            feedback['_id'] = str(feedback['_id'])
        
        return feedback
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error fetching interview feedback: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


async def _org_can_open_file(url: str, key: str, current_user: dict) -> bool:
    """Only an organization may open private files, and only files tied to its own jobs."""
    if current_user.get("user_type") != "organization":
        return False
    org_email = get_org_email(current_user)

    async def owns(job_id) -> bool:
        if not job_id:
            return False
        job = await _find_job_any_state(job_id)
        return bool(job) and (job.get("company") or {}).get("email") == org_email

    parts = key.split("/")
    if len(parts) >= 2 and parts[0] in ("interviews", "transcripts"):
        if parts[1].startswith("job_"):
            return await owns(parts[1])
        fb = await interview_feedback_collection.find_one(
            {"$or": [{"session_id": parts[1]}, {"feedback_id": parts[1]}]}, {"job_id": 1})
        return await owns((fb or {}).get("job_id"))
    if parts[0] == "jds":
        for coll in (open_jobs_collection, ongoing_jobs_collection, closed_jobs_collection):
            if await coll.find_one({"file_path": url, "company.email": org_email}, {"_id": 1}):
                return True
        return False
    if parts[0] == "offers":
        offer = await offer_webhook_collection.find_one({"$or": [{"offer_letter_path": url}, {"offer_letter_url": url}, {"file_path": url}]}, {"job_id": 1})
        return await owns((offer or {}).get("job_id"))
    # uploads/: resumes and profile photos -> the person must have applied to one of this org's jobs
    emails = set()
    async for a in job_applied_collection.find({"$or": [{"resume_url": url}, {"resumeUrl": url}]}, {"job_id": 1, "email": 1}).limit(20):
        if await owns(a.get("job_id")):
            return True
    async for u in user_data_collection.find({"$or": [{"profilePhotoUrl": url}, {"resumeUrl": url}, {"resume_url": url}]}, {"email": 1}).limit(5):
        if u.get("email"):
            emails.add(u["email"])
    for em in emails:
        async for a in job_applied_collection.find({"email": em}, {"job_id": 1}).limit(50):
            if await owns(a.get("job_id")):
                return True
    return False


@app.get("/api/storage/presigned-url")
async def get_presigned_storage_url(
    url: str,
    current_user: dict = Depends(get_current_user)
):
    """
    Return a presigned URL for private S3 content (e.g. interview videos).
    Requires auth. Only allows URLs for our bucket.
    """
    if not url or not url.strip():
        raise HTTPException(status_code=400, detail="url query param required")
    url = url.strip()
    if not is_s3_url(url):
        raise HTTPException(status_code=400, detail="Invalid S3 URL")
    from services.s3_service import _parse_s3_object_url, _parse_s3_website_url
    parsed = _parse_s3_website_url(url) or _parse_s3_object_url(url)
    if not parsed:
        raise HTTPException(status_code=400, detail="Could not parse S3 URL")
    bucket, key = parsed
    if bucket != get_bucket_name():
        raise HTTPException(status_code=403, detail="URL must be for configured bucket")
    if not await _org_can_open_file(url, key or "", current_user):
        raise HTTPException(status_code=403, detail="You don't have access to this file")
    presigned = generate_presigned_url(url, expires_in=3600)
    if not presigned:
        raise HTTPException(status_code=502, detail="Failed to generate presigned URL")
    return {"url": presigned}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5555)
