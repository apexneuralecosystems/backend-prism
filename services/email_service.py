import re
import smtplib
import socket
import os
from pathlib import Path
from email.message import EmailMessage
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from string import Template
from dotenv import load_dotenv
from services.email_layout import (
    render_email, esc, paragraph, section_heading, info_table, callout, bullet_list,
    button_row, link_fallback, link, code_box, signature, text_to_html,
)

# Load environment variables - explicitly set path to backend/.env
backend_dir = Path(__file__).parent.parent
env_path = backend_dir / ".env"
print(f"🔍 [email_service] Loading .env from: {env_path}")
print(f"🔍 [email_service] .env file exists: {env_path.exists()}")

if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=True)
    print("✅ [email_service] .env file loaded successfully")
else:
    print(f"⚠️  [email_service] .env file not found at {env_path}, trying current directory")
    load_dotenv(override=True)
    
# Debug: Show all loaded email-related env vars (TO_EMAIL comes from form, not .env)
print(f"🔍 [email_service] Environment variables after loading:")
for key in ["FROM_EMAIL", "EMAIL_PASSWORD", "SMTP_SERVER", "SMTP_PORT"]:
    value = os.getenv(key)
    if value:
        if "PASSWORD" in key:
            print(f"   {key} = (set)")
        else:
            print(f"   {key} = {value[:30]}..." if len(value) > 30 else f"   {key} = {value}")
    else:
        print(f"   {key} = ❌ NOT FOUND")
print(f"   Note: TO_EMAIL will come from form input (requester's email)")


def send_mail(
    to_emails,
    subject,
    message,
    password,
    from_email,
    html_content=None,
    smtp_server=None,
    smtp_port=None
):
    """
    Send email using SMTP
    
    Args:
        to_emails: Email address(es) to send to (str or list)
        subject: Email subject
        message: Plain text message
        password: SMTP password
        from_email: Sender email address
        html_content: Optional HTML content
        smtp_server: SMTP server address (defaults to env var or smtp.gmail.com)
        smtp_port: SMTP server port (defaults to env var or 587)
    
    Returns:
        bool: True if email sent successfully, False otherwise
    """
    # Get SMTP settings from environment if not provided
    if smtp_server is None:
        smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
    if smtp_port is None:
        smtp_port = int(os.getenv("SMTP_PORT", "587"))
    
    # Ensure to_emails is a list
    if isinstance(to_emails, str):
        to_emails = [to_emails]

    try:
        # Create email message
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From'] = from_email
        msg['To'] = ', '.join(to_emails)  # Use the to_emails parameter (user's email for OTP, fixed email for demo requests)

        # Add plain text version
        text_part = MIMEText(message, 'plain')
        msg.attach(text_part)

        # Add HTML version if provided
        if html_content:
            html_part = MIMEText(html_content, 'html')
            msg.attach(html_part)

        # Connect to SMTP server with timeout
        socket.setdefaulttimeout(10)  # 10 second timeout for connection
        
        try:
            server = smtplib.SMTP(smtp_server, smtp_port, timeout=10)
            server.starttls()  # Secure the connection
            server.login(from_email, password)
            server.send_message(msg)
            server.quit()
        except socket.gaierror as e:
            # DNS resolution failed - check if it's a network issue
            print(f"❌ DNS resolution failed for {smtp_server}. This might be a network connectivity issue.")
            print(f"   Check your internet connection and DNS settings.")
            raise

        print('✅ Successfully sent the email.')
        return True
    except socket.timeout:
        print(f"❌ Email sending timeout: Could not connect to SMTP server {smtp_server}")
        return False
    except socket.gaierror as e:
        print(f"❌ Email DNS error: Could not resolve SMTP server {smtp_server}. Error: {e}")
        print(f"   This usually means:")
        print(f"   1. No internet connection")
        print(f"   2. DNS server is not reachable")
        print(f"   3. Firewall is blocking DNS queries")
        print(f"   4. SMTP server hostname is incorrect")
        print(f"   Please check your network settings and DNS configuration.")
        return False
    except smtplib.SMTPException as e:
        print(f"❌ SMTP error sending email: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error sending email: {e}")
        return False
    finally:
        # Reset timeout
        socket.setdefaulttimeout(None)


def get_email_template():
    """
    Get the HTML email template for demo requests
    """
    body = (
        paragraph("Hi Team,")
        + paragraph(
            "We've received a new demo request for the <strong>Prism Platform</strong>. "
            "Please review the requester details below and prepare the demo accordingly."
        )
        + info_table([
            ("Name", "${name}"),
            ("Email", '<a href="mailto:${email}" style="color:#2563eb;text-decoration:underline;">${email}</a>'),
            ("Phone", "${phone}"),
            ("Company / Organization", "${companyName}"),
            ("Position", "${position}"),
            ("Preferred date & time", "${date}, ${time}"),
            ("Additional notes", "${comments}"),
        ])
        + callout(
            "Please evaluate the request and prepare the demo. Confirm scheduling in reply to this thread.",
            tone="info",
            title="Action required",
        )
        + signature("PRISM - ApexNeural")
    )
    html = render_email(
        title="New demo request",
        eyebrow="Demo request",
        body_html=body,
        preheader="A new PRISM platform demo request has been received.",
        footer_note="You received this because you are on the PRISM team list for demo requests. Need help? support@apexneural.cloud",
    )
    # The result is used with string.Template: escape any literal '$' outside our placeholders
    return html.replace("$", "$$").replace("$${", "${")


def send_demo_request_email(
    name: str,
    email: str,
    phone: str,
    company_name: str,
    position: str,
    date: str,
    time: str,
    comments: str = ""
):
    """
    Send demo request email notification
    
    Args:
        name: Requester's name
        email: Requester's email
        phone: Requester's phone number
        company_name: Company/Organization name
        position: Requester's position
        date: Preferred date
        time: Preferred time
        comments: Additional comments/notes
    
    Returns:
        bool: True if email sent successfully, False otherwise
    """
    # Get email credentials from environment variables (FROM_EMAIL and EMAIL_PASSWORD only)
    # TO_EMAIL comes from the form input (requester's email)
    print(f"\n🔍 [send_demo_request_email] Starting email send process...")
    print(f"🔍 [send_demo_request_email] Current working directory: {os.getcwd()}")
    
    # Try both standard uppercase and the user's mixed case variant
    from_email = os.getenv("FROM_EMAIL") or os.getenv("FROM_email")
    password = os.getenv("EMAIL_PASSWORD")
    # Demo request emails go to fixed recipient (akshaay.kg@apexneural.com)
    # The requester's email is included in the email body, not as recipient
    to_email = os.getenv("TO_EMAIL", "akshaay.kg@apexneural.com")  # Fixed recipient for demo requests
    
    # Detailed debug logging
    print(f"\n🔍 [send_demo_request_email] Checking credentials:")
    print(f"   FROM_EMAIL (from .env): {repr(from_email)}")
    print(f"   EMAIL_PASSWORD (from .env): {'✅ Found (length: ' + str(len(password)) + ')' if password else '❌ MISSING (None or empty)'}")
    print(f"   TO_EMAIL (fixed recipient for demo requests): {repr(to_email)}")
    print(f"   Requester's email (included in body): {repr(email)}")
    
    # Show all environment variables
    print(f"\n🔍 [send_demo_request_email] All environment variables:")
    print(f"   Total env vars: {len(os.environ)}")
    email_related = {k: v for k, v in os.environ.items() if 'EMAIL' in k.upper() or 'FROM' in k.upper() or 'SMTP' in k.upper()}
    if email_related:
        print(f"   Found {len(email_related)} email-related variables:")
        for key, value in sorted(email_related.items()):
            if "PASSWORD" in key:
                masked = "***" + value[-4:] if len(value) > 4 else "***"
                print(f"      {key} = {masked} (length: {len(value)})")
            else:
                print(f"      {key} = {value}")
    else:
        print("   ❌ No email-related environment variables found!")
        print("   Showing first 10 env vars for debugging:")
        for i, (key, value) in enumerate(list(os.environ.items())[:10]):
            print(f"      {key} = {value[:50]}...")
    
    if not from_email or not password:
        print(f"\n❌ [send_demo_request_email] Email credentials from .env not found!")
        print(f"   FROM_EMAIL is missing: {not from_email} (value: {repr(from_email)})")
        print(f"   EMAIL_PASSWORD is missing: {not password}")
        return False
    
    if not to_email:
        print(f"\n❌ [send_demo_request_email] TO_EMAIL (recipient email) is missing!")
        return False
    
    print(f"✅ [send_demo_request_email] All credentials found, proceeding to send email...")
    
    # Get email template
    html_template = get_email_template()
    
    # Replace placeholders in template using Template; every value is HTML-escaped first
    html_content = Template(html_template).substitute(
        name=esc(name),
        email=esc(email),
        phone=esc(phone),
        companyName=esc(company_name),
        position=esc(position),
        date=esc(date),
        time=esc(time),
        comments=esc(comments) if comments else "Info not given"
    )
    
    # Create plain text version
    plain_text = f"""
PRISM - Demo Request

Hi Team,

We've received a new demo request for the Prism Platform. Please review the requester details below and prepare the demo accordingly.

Name: {name}
Email: {email}
Phone: {phone}
Company / Organization: {company_name}
Position: {position}
Preferred Date & Time: {date}, {time}
Additional Notes: {comments if comments else "Info not given"}

Kindly evaluate the request and prepare the demo. Please confirm scheduling in reply to this thread and advise if any additional information is required.

Best regards,
PRISM
APEXNEURAL
"""
    
    # Send email
    subject = "Request for Prism Platform Demo"
    
    return send_mail(
        to_emails=to_email,
        subject=subject,
        message=plain_text,
        password=password,
        from_email=from_email,
        html_content=html_content
    )



async def send_otp_email(email: str, otp: str, purpose: str = "signup"):
    """
    Send OTP email for authentication
    
    Args:
        email: Recipient email address
        otp: 6-digit OTP code
        purpose: Either "signup" or "reset" for password reset
    
    Returns:
        bool: True if email sent successfully, False otherwise
    """
    print(f"\n🔍 [send_otp_email] Starting OTP email send...")
    print(f"🔍 [send_otp_email] Recipient email (from form): {repr(email)}")
    print(f"🔍 [send_otp_email] Purpose: {purpose}")
    
    # Get credentials from environment
    from_email = os.getenv("FROM_EMAIL")
    password = os.getenv("EMAIL_PASSWORD")
    
    print(f"🔍 [send_otp_email] FROM_EMAIL: {from_email}")
    print(f"🔍 [send_otp_email] PASSWORD: {'SET' if password else 'NOT SET'}")
    
    if not from_email or not password:
        print(f"❌ [send_otp_email] Email credentials not found!")
        return False
    
    # Verify recipient email is provided (from user's form input)
    if not email:
        print(f"❌ [send_otp_email] Recipient email is missing!")
        return False
    
    print(f"✅ [send_otp_email] Sending OTP to user's email: {email}")
    
    subject = "Verify Your Email - PRISM" if purpose == "signup" else "Reset Your Password - PRISM"
    
    purpose_text = "verify your email" if purpose == "signup" else "reset your password"
    
    safe_purpose = esc(purpose_text)
    body = (
        paragraph("Hello,")
        + paragraph(f"You requested to {safe_purpose}. Use the verification code below to complete your request:")
        + code_box(otp)
        + paragraph("This code is valid for <strong>10 minutes</strong>. Enter it in the verification form to proceed.")
        + callout(
            "Never share this code with anyone. PRISM staff will never ask for your OTP.",
            tone="warning",
            title="Security notice",
        )
        + paragraph(
            "If you didn't request this code, please ignore this email or contact our support team "
            "if you have concerns about your account security.",
            muted=True, size=13, margin="8px 0 0",
        )
    )
    html_content = render_email(
        title="Your verification code" if purpose == "signup" else "Reset your password",
        eyebrow="Secure sign-in",
        body_html=body,
        preheader=f"Your PRISM verification code is {otp}. It expires in 10 minutes.",
        footer_note="You received this because someone requested a verification code for this email address on PRISM. This is an automated message, please do not reply.",
    )

    plain_text = f"""
PRISM - Email Verification

Hello,

You requested to {purpose_text}. Please use the following verification code:

OTP Code: {otp}

This code is valid for 10 minutes.

Enter this code in the verification form to proceed.

Security Notice: Never share this code with anyone. PRISM staff will never ask for your OTP.

If you didn't request this code, please ignore this email or contact support if you have concerns.

Sent by PRISM - ApexNeural
This is an automated message. Please do not reply to this email.
"""
    
    # OTP emails go to the user's email address from the form (user_data.email)
    # This is different from demo requests which go to a fixed recipient
    print(f"✅ [send_otp_email] Final confirmation - Sending to user's email: {email}")
    
    return send_mail(
        to_emails=email,  # User's email from form (user_data.email or email from forgot-password form)
        subject=subject,
        message=plain_text,
        password=password,
        from_email=from_email,
        html_content=html_content
    )


def send_email_with_attachment(to_email: str, subject: str, html_content: str, attachment_path: str = None, attachment_name: str = None):
    """Send email with single attachment"""
    from email.mime.base import MIMEBase
    from email import encoders
    
    from_email = os.getenv("FROM_EMAIL") or os.getenv("FROM_email")
    password = os.getenv("EMAIL_PASSWORD")
    
    if not from_email or not password:
        print(f"❌ Email credentials not found")
        return False
    
    msg = MIMEMultipart()
    msg["From"] = from_email
    msg["To"] = to_email
    msg["Subject"] = subject
    
    msg.attach(MIMEText(html_content, "html"))
    
    if attachment_path and os.path.exists(attachment_path):
        with open(attachment_path, "rb") as attachment:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(attachment.read())
            encoders.encode_base64(part)
            part.add_header(
                "Content-Disposition",
                f'attachment; filename="{attachment_name or os.path.basename(attachment_path)}"'
            )
            msg.attach(part)
    
    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(from_email, password)
            server.sendmail(from_email, to_email, msg.as_string())
        print(f"✅ Email with attachment sent to {to_email}")
        return True
    except Exception as e:
        print(f"❌ Error sending email with attachment: {e}")
        return False


def send_email_with_attachments(to_email: str, subject: str, html_content: str, attachments: list):
    """Send email with multiple attachments"""
    from email.mime.base import MIMEBase
    from email import encoders
    
    from_email = os.getenv("FROM_EMAIL") or os.getenv("FROM_email")
    password = os.getenv("EMAIL_PASSWORD")
    
    if not from_email or not password:
        print(f"❌ Email credentials not found")
        return False
    
    msg = MIMEMultipart()
    msg["From"] = from_email
    msg["To"] = to_email
    msg["Subject"] = subject
    
    msg.attach(MIMEText(html_content, "html"))
    
    for attachment_path, attachment_name in attachments:
        if attachment_path and os.path.exists(attachment_path):
            with open(attachment_path, "rb") as attachment:
                part = MIMEBase("application", "octet-stream")
                part.set_payload(attachment.read())
                encoders.encode_base64(part)
                part.add_header(
                    "Content-Disposition",
                    f'attachment; filename="{attachment_name}"'
                )
                msg.attach(part)
    
    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(from_email, password)
            server.sendmail(from_email, to_email, msg.as_string())
        print(f"✅ Email with attachments sent to {to_email}")
        return True
    except Exception as e:
        print(f"❌ Error sending email with attachments: {e}")
        return False


async def send_interview_confirmation_emails(
    applicant_email: str,
    applicant_name: str,
    interviewer_emails: list,
    interview_date: str,
    interview_time: str,
    meeting_link: str,
    round_name: str,
    org_name: str,
    job_id: str,
    location_type: str = "online",
    location: str = None,
    feedback_form_link: str = None,
    jd_file_path: str = None,
    resume_file_path: str = None,
    previous_rounds_section: str = None,
    is_first_round: bool = True,
    transcript_url: str = None,
    transcript_attachment_path: str = None,
) -> bool:
    """
    Send interview confirmation emails to applicant and interviewers.
    If previous_rounds_section is provided, it is shown to interviewers; otherwise
    is_first_round controls showing "This is the first round."
    AI transcript: use transcript_url (S3 link in body) or transcript_attachment_path (local file attach).
    """
    try:
        # Build conditional HTML parts
        safe_name = esc(applicant_name)
        safe_round = esc(round_name)
        safe_org = esc(org_name)
        location_rows = []
        join_buttons = []
        instruction_text = "arrive at the location"

        if location_type == "online":
            location_rows.append(("Location", "Online"))
            if meeting_link:
                location_rows.append(("Meeting link", link(meeting_link)))
                join_buttons.append(("Join meeting", meeting_link, "primary"))
            instruction_text = "join the meeting"
        elif location_type == "offline":
            location_rows.append(("Location", "Offline"))
            if location:
                location_rows.append(("Interview address", esc(location)))
            # For offline interviews, still include meeting link and feedback form
            if meeting_link:
                location_rows.append(("Meeting link (backup / virtual option)", link(meeting_link)))
                join_buttons.append(("Join meeting (backup)", meeting_link, "primary"))
            instruction_text = "arrive at the location"

        # Send email to applicant
        applicant_body = (
            paragraph(f"Dear {safe_name},")
            + paragraph(
                f"Great news! Your interview for <strong>{safe_round}</strong> at <strong>{safe_org}</strong> "
                "has been successfully scheduled."
            )
            + info_table([("Date", esc(interview_date)), ("Time", esc(interview_time))] + location_rows)
            + (button_row(join_buttons) if join_buttons else "")
            + callout(f"Please {instruction_text} on time. The job description is attached for your reference.", tone="info")
            + signature(f"{safe_org} Team")
        )
        applicant_html = render_email(
            title="Your interview is scheduled",
            eyebrow="Interview confirmed",
            body_html=applicant_body,
            preheader=f"{round_name} at {org_name} on {interview_date}, {interview_time}.",
            footer_note=f"You received this because you applied for a role at {org_name} through PRISM.",
        )

        send_email_with_attachment(
            to_email=applicant_email,
            subject=f"Interview Scheduled - {round_name} at {org_name}",
            html_content=applicant_html,
            attachment_path=jd_file_path,
            attachment_name="Job_Description.pdf"
        )

        # Build conditional HTML for interviewer email
        interviewer_location_rows = []
        if location_type == "online" and meeting_link:
            interviewer_location_rows += [("Location", "Online"), ("Meeting link", link(meeting_link))]
        elif location_type == "offline":
            interviewer_location_rows.append(("Location", "Offline"))
            if location:
                interviewer_location_rows.append(("Interview address", esc(location)))
            # For offline interviews, still include meeting link
            if meeting_link:
                interviewer_location_rows.append(("Meeting link (backup / virtual option)", link(meeting_link)))

        feedback_form_section = ""
        if feedback_form_link:
            feedback_form_section = (
                section_heading("Interview feedback required")
                + paragraph("After conducting the interview, please fill out the feedback form to complete the evaluation process.")
                + button_row([("Fill feedback form", feedback_form_link, "primary")])
                + paragraph(
                    "<strong>Note:</strong> This form can only be submitted once. "
                    "Please ensure all information is accurate before submitting.",
                    muted=True, size=13,
                )
            )

        # Previous rounds / first round section for interviewer (always show)
        section_content = (previous_rounds_section or "").strip()
        if not section_content or is_first_round:
            section_content = "<p style=\"margin: 0;\"><strong>Previous rounds:</strong> This is the first round.</p>"
        transcript_note = ""
        if "data-prism-ai-media" in section_content:
            pass  # transcript + video links are already shown under the AI interview round
        elif transcript_url:
            transcript_note = (
                '<p style="margin: 12px 0 0 0; font-size: 14px;"><strong>An AI interview was conducted.</strong> '
                f'{link(transcript_url, "View transcript")}.</p>'
            )
        elif transcript_attachment_path and os.path.exists(transcript_attachment_path):
            transcript_note = '<p style="margin: 12px 0 0 0; font-size: 14px;"><strong>An AI interview was conducted.</strong> The transcript is attached to this email.</p>'
        previous_rounds_block = (
            section_heading("Previous rounds")
            + callout(f"{section_content}{transcript_note}", tone="neutral")
        )

        # Send email to interviewers
        interviewer_body = (
            paragraph("Hello,")
            + paragraph("An interview has been scheduled and assigned to you. Please find the details below.")
            + info_table([
                ("Candidate", safe_name),
                ("Round", safe_round),
                ("Date", esc(interview_date)),
                ("Time", esc(interview_time)),
            ] + interviewer_location_rows)
            + previous_rounds_block
            + feedback_form_section
            + callout("The candidate's resume and job description are attached for your review.", tone="neutral")
            + signature(f"{safe_org} Team")
        )
        interviewer_html = render_email(
            title="You've been assigned an interview",
            eyebrow="Interview scheduled",
            body_html=interviewer_body,
            preheader=f"{applicant_name} - {round_name} on {interview_date}, {interview_time}.",
            footer_note=f"You received this because you were added as an interviewer for {org_name} on PRISM.",
        )
        
        # Send to each interviewer
        attachments = []
        if jd_file_path:
            attachments.append((jd_file_path, "Job_Description.pdf"))
        if resume_file_path:
            attachments.append((resume_file_path, f"{applicant_name}_Resume.pdf"))
        if not transcript_url and transcript_attachment_path and os.path.exists(transcript_attachment_path):
            attachments.append((transcript_attachment_path, "AI_Interview_Transcript.txt"))

        for interviewer_email in interviewer_emails:
            send_email_with_attachments(
                to_email=interviewer_email,
                subject=f"Interview Scheduled - {applicant_name} - {round_name}",
                html_content=interviewer_html,
                attachments=attachments
            )
        
        return True
        
    except Exception as e:
        print(f"❌ Error sending interview confirmation emails: {e}")
        import traceback
        traceback.print_exc()
        return False


async def send_no_slots_notification_email(
    org_email: str,
    org_name: str,
    team_name: str,
    days_checked: int = 30,
    reason: str = "all_busy",
    candidate_name: str = "",
    job_role: str = "",
    round_name: str = "",
    unreadable_members: list = None,
) -> bool:
    """
    Send email to organization when no interview slots are available
    """
    try:
        from_email = os.getenv("FROM_EMAIL") or os.getenv("FROM_email")
        password = os.getenv("EMAIL_PASSWORD")
        
        if not from_email or not password:
            print(f"❌ Email credentials not found")
            return False
        
        safe_team = esc(team_name)
        unreadable = reason == "calendar_unreadable"
        who = [("Candidate", esc(candidate_name))] if candidate_name else []
        if job_role:
            who.append(("Role", esc(job_role)))
        if round_name:
            who.append(("Round", esc(round_name)))
        who.append(("Team", safe_team))
        if unreadable:
            problem = (f"A candidate opened their scheduling link, but PRISM could not read the calendars of the "
                       f"<strong>{safe_team}</strong> team, so no interview times could be shown.")
            actions = [
                "<strong>Check each member's Calendar link</strong> in Team settings (it must be the iCal address ending in .ics)"
                + (f": {esc(', '.join(unreadable_members))}" if unreadable_members else ""),
                "Ask the candidate to open the same scheduling link again after fixing the links",
            ]
        else:
            problem = (f"All members of <strong>{safe_team}</strong> are busy for the next {int(days_checked)} days, "
                       "so the candidate could not pick an interview time.")
            actions = [
                f"<strong>Add more team members</strong> to {safe_team} or free up time in their calendars",
                "<strong>Coordinate manually</strong> with the candidate for another time",
            ]
        body = (
            paragraph(f"Dear {esc(org_name)} Team,")
            + callout(problem, tone="warning", title="Calendars could not be read" if unreadable else "No slots available")
            + info_table(who)
            + section_heading("What to do")
            + bullet_list(actions)
            + paragraph(
                "This is an automated notification sent when the system detects no available interview slots.",
                muted=True, size=13,
            )
            + signature("PRISM System")
        )
        html_body = render_email(
            title="No interview slots available",
            eyebrow="Scheduling alert",
            body_html=body,
            preheader=(f"PRISM could not read the {team_name} team's calendars." if unreadable
                       else f"All members of {team_name} are busy for the next {int(days_checked)} days."),
            footer_note=f"You received this because you manage interview scheduling for {org_name} on PRISM.",
        )

        plain_text = f"""
No Interview Slots Available

Dear {org_name} Team,

{("PRISM could not read the calendars of the " + team_name + " team, so no interview times could be shown.") if unreadable else ("All members of " + team_name + " are busy for the next " + str(int(days_checked)) + " days, so no interview times could be shown.")}
Candidate: {candidate_name or "-"}   Role: {job_role or "-"}   Round: {round_name or "-"}

What to do:
- {"Check each member's Calendar link in Team settings (iCal address ending in .ics)" if unreadable else "Add more team members or free up time in their calendars"}
- Coordinate with the candidate if needed

This notification is sent automatically when the system detects no available slots.

Best regards,
PRISM System
"""

        subject = (f"Action needed: {team_name} calendars could not be read" if unreadable
                   else f"No interview slots available - {team_name}") + (f" ({candidate_name})" if candidate_name else "")
        
        return send_mail(
            to_emails=org_email,
            subject=subject,
            message=plain_text,
            password=password,
            from_email=from_email,
            html_content=html_body
        )
        
    except Exception as e:
        print(f"❌ Error sending no slots notification email: {e}")
        return False


async def send_interview_form_email(
    applicant_email: str,
    applicant_name: str,
    form_link: str,
    round_name: str,
    org_name: str
) -> bool:
    """
    Send interview scheduling form email to applicant
    
    Args:
        applicant_email: Applicant's email address
        applicant_name: Applicant's name
        form_link: Link to the scheduling form
        round_name: Name of the interview round
        org_name: Organization name
        
    Returns:
        bool: True if email sent successfully, False otherwise
    """
    try:
        from_email = os.getenv("FROM_EMAIL") or os.getenv("FROM_email")
        password = os.getenv("EMAIL_PASSWORD")
        
        if not from_email or not password:
            print(f"❌ Email credentials not found")
            return False
        
        safe_org = esc(org_name)
        body = (
            paragraph(f"Dear {esc(applicant_name)},")
            + paragraph(
                f"Congratulations! You have been selected for the <strong>{esc(round_name)}</strong> "
                f"at <strong>{safe_org}</strong>."
            )
            + paragraph(
                "We're excited to move forward with your application. Please choose a date and time "
                "that works best for you from the available slots."
            )
            + button_row([("Schedule your interview", form_link, "primary")])
            + link_fallback(form_link)
            + signature(f"{safe_org} Team")
        )
        html_body = render_email(
            title="Schedule your interview",
            eyebrow="Next step",
            body_html=body,
            preheader=f"Pick a time for your {round_name} with {org_name}.",
            footer_note=f"You received this because you applied for a role at {org_name} through PRISM.",
        )

        plain_text = f"""Interview Scheduling

Dear {applicant_name},

Congratulations! You have been selected for the {round_name} at {org_name}.

Please click the link below to schedule your interview by selecting a convenient date and time slot:

{form_link}

Best regards,
{org_name} Team
"""

        subject = f"Schedule Your {round_name} Interview - {org_name}"
        
        return send_mail(
            to_emails=applicant_email,
            subject=subject,
            message=plain_text,
            password=password,
            from_email=from_email,
            html_content=html_body
        )
        
    except Exception as e:
        print(f"❌ Error sending interview form email: {e}")
        return False


async def send_interview_feedback_form_email(
    interviewer_email: str,
    interviewer_name: str,
    applicant_name: str,
    applicant_email: str,
    round_name: str,
    interview_date: str,
    interview_time: str,
    feedback_form_link: str,
    job_id: str,
    location_type: str = "online",
    location: str = None,
    meeting_link: str = None,
    resume_file_path: str = None,
    jd_file_path: str = None
) -> bool:
    """
    Send interview feedback form link to interviewer with resume and JD
    """
    try:
        safe_round = esc(round_name)
        rows = [
            ("Date", esc(interview_date)),
            ("Time", esc(interview_time)),
            ("Round", safe_round),
            ("Location type", esc((location_type or "").capitalize())),
        ]
        if location_type == "online" and meeting_link:
            rows.append(("Meeting link", link(meeting_link)))
        elif location_type == "offline" and location:
            rows.append(("Interview location", esc(location)))

        body = (
            paragraph(f"Dear {esc(interviewer_name)},")
            + paragraph(
                f"You recently conducted an interview with <strong>{esc(applicant_name)}</strong> "
                f"({link('mailto:' + (applicant_email or ''), applicant_email or '')}) for the <strong>{safe_round}</strong>."
            )
            + info_table(rows)
            + paragraph("Please fill out the feedback form to complete the interview evaluation.")
            + button_row([("Fill feedback form", feedback_form_link, "primary")])
            + link_fallback(feedback_form_link)
            + callout(
                "This form can only be submitted once. Please ensure all information is accurate before submitting.",
                tone="warning",
                title="Important",
            )
            + callout("The candidate's resume and job description are attached for your reference.", tone="neutral")
            + signature("PRISM System")
        )
        html_body = render_email(
            title="Interview feedback required",
            eyebrow="Action needed",
            body_html=body,
            preheader=f"Please submit your feedback for {applicant_name} ({round_name}).",
            footer_note="You received this because you were the interviewer for this round on PRISM.",
        )

        plain_text = f"""Interview Feedback Required

Dear {interviewer_name},

You recently conducted an interview with {applicant_name} ({applicant_email}) for the {round_name}.

Interview Details:
Date: {interview_date}
Time: {interview_time}
Round: {round_name}

Please fill out the feedback form to complete the interview process:
{feedback_form_link}

Note: This form can only be submitted once. Please ensure all information is accurate before submitting.

The candidate's resume and job description are attached for your reference.

Best regards,
PRISM System
"""

        subject = f"Interview Feedback Form - {round_name} - {applicant_name}"
        
        # Prepare attachments
        attachments = []
        if jd_file_path and os.path.exists(jd_file_path):
            attachments.append((jd_file_path, f"Job_Description_{job_id}.pdf"))
        if resume_file_path and os.path.exists(resume_file_path):
            attachments.append((resume_file_path, f"Resume_{applicant_name.replace(' ', '_')}.pdf"))
        
        if attachments:
            send_email_with_attachments(
                to_email=interviewer_email,
                subject=subject,
                html_content=html_body,
                attachments=attachments
            )
        else:
            send_email_with_attachment(
                to_email=interviewer_email,
                subject=subject,
                html_content=html_body,
                attachment_path=None,
                attachment_name=None
            )
        
        print(f"✅ Feedback form email sent to {interviewer_email}")
        return True
        
    except Exception as e:
        print(f"❌ Error sending feedback form email: {e}")
        import traceback
        traceback.print_exc()
        return False


async def send_offer_letter_email(
    applicant_email: str,
    applicant_name: str,
    org_name: str,
    job_role: str,
    offer_letter_path: str,
    form_link: str
) -> bool:
    """
    Send offer letter email with attachment and accept/reject form link
    """
    try:
        from_email = os.getenv("FROM_EMAIL") or os.getenv("FROM_email")
        password = os.getenv("EMAIL_PASSWORD")
        
        if not from_email or not password:
            print(f"❌ Email credentials not found")
            return False
        
        # Read offer letter file
        with open(offer_letter_path, 'rb') as f:
            offer_letter_data = f.read()
            _ext = os.path.splitext(offer_letter_path)[1] or ".pdf"
            _who = re.sub(r"[^A-Za-z0-9]+", "_", applicant_name or "").strip("_") or "Candidate"
            offer_letter_name = f"Offer_Letter_{_who}{_ext}"
        
        safe_name = esc(applicant_name)
        safe_org = esc(org_name)
        safe_role = esc(job_role)
        body = (
            paragraph(f"Dear {safe_name},")
            + paragraph(
                f"We are thrilled to inform you that you have been <strong>selected for the role of {safe_role}</strong> "
                f"at <strong>{safe_org}</strong>."
            )
            + paragraph("This is an exciting milestone in your career journey, and we're delighted to have you join our team.")
            + callout(
                "Your offer letter is attached to this email with all the details about your role, compensation, and benefits.",
                tone="success",
                title="Offer letter attached",
            )
            + paragraph("Please review the offer and let us know your decision:", margin="8px 0 12px")
            + button_row([
                ("Accept offer", f"{form_link}&response=accept", "primary"),
                ("Reject offer", f"{form_link}&response=reject", "secondary"),
            ])
            + link_fallback(form_link, "If the buttons don't work, copy and paste this link into your browser:")
            + paragraph("We're excited to welcome you aboard!", margin="24px 0 0")
            + signature(f"{safe_org} Team")
        )
        html_body = render_email(
            title="Congratulations! You've received an offer",
            eyebrow="Offer letter",
            body_html=body,
            preheader=f"Your offer letter for {job_role} at {org_name} is attached.",
            footer_note=f"You received this because you applied for {job_role} at {org_name} through PRISM.",
        )

        # Create a concise plain text version (for email clients that don't support HTML)
        plain_text = f"""Congratulations!

Dear {applicant_name},

We are thrilled to inform you that you have been selected for the role of {job_role} at {org_name}!

Your offer letter is attached to this email with all the details about your role, compensation, and benefits.

Please review the offer and let us know your decision by visiting:
{form_link}

We're excited to welcome you aboard!

Best regards,
{org_name} Team

---
Sent by PRISM - ApexNeural
This is an automated message. Please do not reply to this email.
"""

        subject = f"Offer Letter - {org_name}"
        
        # Create email with multipart/alternative for proper email client handling
        msg = MIMEMultipart('mixed')
        msg['From'] = from_email
        msg['To'] = applicant_email
        msg['Subject'] = subject
        
        # Create multipart/alternative container for text and HTML
        msg_alternative = MIMEMultipart('alternative')
        msg.attach(msg_alternative)
        
        # Attach plain text and HTML as alternatives (email client will choose one)
        msg_alternative.attach(MIMEText(plain_text, 'plain'))
        msg_alternative.attach(MIMEText(html_body, 'html'))
        
        # Attach offer letter
        attachment = MIMEBase('application', 'octet-stream')
        attachment.set_payload(offer_letter_data)
        encoders.encode_base64(attachment)
        attachment.add_header(
            'Content-Disposition',
            f'attachment; filename="{offer_letter_name}"'
        )
        msg.attach(attachment)
        
        # Send email
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(from_email, password)
        server.send_message(msg)
        server.quit()
        
        print(f"✅ Offer letter email sent to {applicant_email}")
        return True
        
    except Exception as e:
        print(f"❌ Error sending offer letter email: {e}")
        import traceback
        traceback.print_exc()
        return False


async def send_generic_email(to_email: str, subject: str, body: str) -> bool:
    """
    Send a generic email with plain text body
    
    Args:
        to_email: Recipient email address
        subject: Email subject
        body: Plain text email body
        
    Returns:
        bool: True if email sent successfully, False otherwise
    """
    try:
        from_email = os.getenv("FROM_EMAIL") or os.getenv("FROM_email")
        password = os.getenv("EMAIL_PASSWORD")
        
        if not from_email or not password:
            print(f"❌ Email credentials not found")
            return False
        
        return send_mail(
            to_emails=to_email,
            subject=subject,
            message=body,
            password=password,
            from_email=from_email,
            html_content=render_email(title=subject, body_html=text_to_html(body)),
        )
    except Exception as e:
        print(f"❌ Error sending generic email: {e}")
        return False


async def send_member_invitation_email(member_email: str, member_name: str, org_name: str, invite_link: str):
    """
    Send organization member invitation email
    """
    from_email = os.getenv("FROM_EMAIL")
    password = os.getenv("EMAIL_PASSWORD")
    
    if not from_email or not password:
        print("❌ Email credentials not configured")
        return False
    
    subject = f"You've been invited to join {org_name} on PRISM"
    
    safe_org = esc(org_name)
    body = (
        paragraph(f"Hello {esc(member_name)},")
        + paragraph(f"You have been invited to join <strong>{safe_org}</strong> as a team member on PRISM.")
        + paragraph("As a team member, you will be able to:", margin="0 0 8px")
        + bullet_list([
            "Post and manage your own job postings",
            "Manage applicants for your jobs",
            "Create and manage interview teams",
            "View organization analytics",
        ])
        + paragraph("Use the button below to accept or reject this invitation.")
        + button_row([("Respond to invitation", invite_link, "primary")])
        + link_fallback(invite_link)
    )
    html_content = render_email(
        title=f"Join {org_name} on PRISM",
        eyebrow="Team invitation",
        body_html=body,
        preheader=f"{org_name} has invited you to join their hiring team on PRISM.",
        footer_note=f"This invitation was sent by {org_name}. If you weren't expecting it, you can ignore this email.",
    )

    message = f"""Hello {member_name},

You have been invited to join {org_name} as a team member on PRISM.

Click this link to respond: {invite_link}

Sent by PRISM - ApexNeural
"""
    
    return send_mail(
        to_emails=member_email,
        subject=subject,
        message=message,
        password=password,
        from_email=from_email,
        html_content=html_content
    )


async def send_ai_interview_invitation_email(
    applicant_email: str,
    applicant_name: str,
    interview_link: str,
    round_name: str,
    org_name: str,
    job_id: str,
    jd_file_path: str = None,
    duration_minutes: int = None,
) -> bool:
    """
    Send AI interview invitation email to applicant.
    Emphasizes AI-conducted interview with technical requirements.
    If jd_file_path is provided and exists, attaches the JD (PDF/DOCX) to the email.
    """
    try:
        from_email = os.getenv("FROM_EMAIL")
        password = os.getenv("EMAIL_PASSWORD")
        
        if not from_email or not password:
            print("❌ Email credentials not configured")
            return False
        
        subject = f"AI Interview Invitation - {round_name} at {org_name}"
        
        # HTML email content with modern styling
        safe_name = esc(applicant_name)
        safe_round = esc(round_name)
        safe_org = esc(org_name)
        body = (
            paragraph(f"Dear {safe_name},")
            + paragraph(
                f"Congratulations! You have been selected for an AI-powered interview for "
                f"<strong>{safe_round}</strong> at <strong>{safe_org}</strong>."
            )
            + info_table([
                ("Round", safe_round),
                ("Company", safe_org),
                ("Duration", f"About {int(duration_minutes)} minutes" if duration_minutes else "15-20 minutes"),
                ("Format", "Real-time voice conversation with AI"),
            ])
            + section_heading("Technical requirements")
            + bullet_list([
                "Chrome or Edge browser (latest version recommended)",
                "Working microphone and your laptop or phone speaker (no headphones needed)",
                "Stable internet connection",
                "Quiet environment for the interview",
                "Screen sharing permission (for recording purposes)",
            ])
            + callout(
                "The AI interviewer will ask you questions based on your resume and the job requirements. "
                "The interview will be recorded for evaluation purposes.",
                tone="info",
            )
            + button_row([("Start AI interview", interview_link, "primary")])
            + link_fallback(interview_link)
            + signature(f"{safe_org} Team")
        )
        html_content = render_email(
            title="You're invited to an AI interview",
            eyebrow="AI interview",
            body_html=body,
            preheader=f"{round_name} at {org_name}: start your AI interview when you're ready.",
            footer_note=(
                f"You received this because you applied for a role at {org_name} through PRISM. "
                "Please make sure you meet the technical requirements before starting."
            ),
        )

        # Plain text version
        message = f"""Dear {applicant_name},

Congratulations! You have been selected for an AI-powered interview for {round_name} at {org_name}.

AI-POWERED INTERVIEW

Interview Details:
- Round: {round_name}
- Company: {org_name}
- Duration: {f"About {int(duration_minutes)} minutes" if duration_minutes else "15-20 minutes"}
- Format: Real-time voice conversation with AI

Technical Requirements:
- Chrome or Edge browser (latest version)
- Working microphone and your laptop or phone speaker (no headphones needed)
- Stable internet connection
- Quiet environment
- Screen sharing permission

Click this link to start your interview: {interview_link}

The AI interviewer will ask you questions based on your resume and the job requirements. The interview will be recorded for evaluation purposes.

Best regards,
{org_name} Team

Sent by PRISM - ApexNeural
"""
        
        if jd_file_path and os.path.exists(jd_file_path):
            success = send_email_with_attachment(
                to_email=applicant_email,
                subject=subject,
                html_content=html_content,
                attachment_path=jd_file_path,
                attachment_name=os.path.basename(jd_file_path) or "Job_Description.pdf"
            )
        else:
            success = send_mail(
                to_emails=applicant_email,
                subject=subject,
                message=message,
                password=password,
                from_email=from_email,
                html_content=html_content
            )
        
        if success:
            print(f"✅ AI interview invitation email sent to {applicant_email}")
        else:
            print(f"❌ Failed to send AI interview invitation email to {applicant_email}")
        
        return success
        
    except Exception as e:
        print(f"❌ Error in send_ai_interview_invitation_email: {e}")
        import traceback
        traceback.print_exc()
        return False
