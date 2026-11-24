"""Resume Parser - extracts a structured profile from raw resume text.

Uses OpenAI structured outputs (strict JSON schema) so the response is always valid
JSON with a fixed shape. ``parse()`` returns the same keys as before (consumed by
main.py, EmployeeComparator, JDAnalyzer and stored as ``parsed_resume_data``):

    Name, Number, Email, State, City, Country                      -> str
    School, Skills, Certifications, Activities_Hobbies,
    Achievements, Languages                                         -> list[str]
    Education  -> list[{College, Degree, Specialization, Grade}]
    Projects   -> list[{ProjectName, TechStack, Description}]
    Experience -> list[{Company, Role, Duration, Description}]

Missing values are "info not available in resume" (lists hold that single string),
exactly as before, so stored data stays compatible.
"""
import io
import json
from datetime import date
from typing import Any, Dict, List

from .output_formatter import (
    NOT_AVAILABLE,
    STR,
    STR_LIST,
    AgentError,
    call_openai_json,
    clean_str,
    obj,
    resolve_model,
)

MAX_RESUME_CHARS = 60000

RESUME_SCHEMA = obj(
    {
        "Name": STR,
        "Number": STR,
        "Email": STR,
        "State": STR,
        "City": STR,
        "Country": STR,
        "School": STR_LIST,
        "Skills": STR_LIST,
        "Certifications": STR_LIST,
        "Activities_Hobbies": STR_LIST,
        "Achievements": STR_LIST,
        "Languages": STR_LIST,
        "Education": {
            "type": "array",
            "items": obj({"College": STR, "Degree": STR, "Specialization": STR, "Grade": STR}),
        },
        "Projects": {
            "type": "array",
            "items": obj({"ProjectName": STR, "TechStack": STR, "Description": STR}),
        },
        "Experience": {
            "type": "array",
            "items": obj({"Company": STR, "Role": STR, "Duration": STR, "Description": STR}),
        },
    }
)

RESUME_SYSTEM_PROMPT = f"""You are a precise resume information extractor for a hiring platform.
You receive raw text extracted from a resume PDF (layout may be broken, columns merged).
Extract the candidate's information into the required JSON schema.

STRICT RULES
- Use ONLY information written in the resume text. Never invent, guess or infer values
  (no guessed locations, grades, companies, dates or skills).
- If a single-value field is not present, use exactly "{NOT_AVAILABLE}".
- If a list field has no entries, return an empty list [].
- Keep names of companies, colleges, skills and certifications as written (fix only obvious
  PDF artefacts such as broken spacing or stray bullets).
- Do not duplicate entries.

FIELDS
- Name, Number (phone), Email: as written.
- City, State, Country: the candidate's current location if stated; otherwise the location
  of their most recent education if explicitly stated. Do not derive a country from a phone code.
- School: schools attended (10th / 12th / high school / diploma), one string each,
  e.g. "ABC Public School, Pune - 12th (CBSE), 92%".
- Education: one object per college/university degree (most recent first):
  College, Degree (e.g. B.Tech, M.Sc, MBA), Specialization (field of study),
  Grade (CGPA/percentage as written, else "{NOT_AVAILABLE}").
- Experience: one object per job/internship (most recent first):
  Company, Role (job title; append " (Intern)" for internships),
  Duration: the date range as written followed by the computed length, e.g.
  "Jan 2020 - Feb 2023 (3 years 1 month)". Treat "Present"/"Current" as today ({{today}}).
  If no dates are given use "{NOT_AVAILABLE}".
  Description: 1-3 sentences of responsibilities, technologies and measurable impact;
  include client names if the resume names them as "Client: <name>".
- Projects: ProjectName, TechStack (comma-separated technologies), Description (1-2 sentences).
- Skills: individual technical skills (languages, frameworks, libraries, tools, databases,
  cloud services, methodologies). Split grouped lines like "Python/Java" into separate items.
  Do not add skills that only appear implicitly.
- Certifications, Achievements, Activities_Hobbies, Languages (spoken languages only):
  one short string per item.
"""


class ResumeParser:
    """Parses raw resume text into the structured profile dict."""

    def __init__(self, model_name: str = None, temperature: float = 0.0, client: Any = None):
        self.model_name = model_name or resolve_model("OPENAI_RESUME_PARSER_MODEL")
        self.temperature = temperature
        self._client = client  # injected in tests; otherwise created lazily on first parse

    # ------------------------------------------------------------------ #
    def extract_text_from_pdf(self, pdf_file: bytes) -> str:
        """Extract text from PDF bytes (no LLM / API key needed)."""
        try:
            import PyPDF2

            reader = PyPDF2.PdfReader(io.BytesIO(pdf_file))
            pages = [(page.extract_text() or "") for page in reader.pages]
            return "\n".join(pages)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"Failed to extract text from PDF: {str(e)}")

    def parse(self, resume_text: str) -> Dict[str, Any]:
        """Parse raw resume text into the normalized profile dict.

        Raises ValueError if the text is empty or the model output is unusable.
        """
        if not resume_text or len(resume_text.strip()) < 10:
            raise ValueError("Resume text is empty or too short to parse")
        text = resume_text.strip()[:MAX_RESUME_CHARS]
        try:
            data = call_openai_json(
                system_prompt=RESUME_SYSTEM_PROMPT.replace("{today}", date.today().strftime("%b %Y")),
                user_prompt=f"Resume text:\n<<<\n{text}\n>>>",
                schema_name="parsed_resume",
                schema=RESUME_SCHEMA,
                model=self.model_name,
                max_tokens=4000,
                temperature=self.temperature,
                client=self._client,
            )
        except AgentError as e:
            print(f"[ERROR] ResumeParser failed: {e}")
            raise ValueError(f"Failed to parse resume with AI: {e}") from e
        if isinstance(data.get("output"), dict):  # tolerate the legacy {"output": {...}} wrapper
            data = data["output"]
        return self._normalize_output(data)

    # ----------------------- normalization helpers ----------------------- #

    @staticmethod
    def _dedup_list(items):
        seen = set()
        deduped = []
        for item in items:
            key = json.dumps(item, sort_keys=True) if isinstance(item, (dict, list)) else str(item).lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped

    @staticmethod
    def _value(value: Any) -> str:
        text = clean_str(value)
        if not text or text.lower() in {"n/a", "na", "none", "null", "not available", "unknown"}:
            return NOT_AVAILABLE
        return text

    def _normalize_output(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure every field exists with the right type; placeholders where missing."""
        data = data if isinstance(data, dict) else {}
        result: Dict[str, Any] = {
            k: self._value(data.get(k)) for k in ("Name", "Number", "Email", "State", "City", "Country")
        }

        for field in ("School", "Skills", "Certifications", "Activities_Hobbies", "Achievements", "Languages"):
            value = data.get(field, [])
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list):
                value = []
            items = [self._value(v) for v in value]
            items = self._dedup_list([v for v in items if v != NOT_AVAILABLE])
            result[field] = items or [NOT_AVAILABLE]

        def normalize_obj_list(items, keys: List[str]):
            if not isinstance(items, list):
                items = []
            normalized = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                norm = {k: self._value(item.get(k)) for k in keys}
                if all(v == NOT_AVAILABLE for v in norm.values()):
                    continue
                normalized.append(norm)
            normalized = self._dedup_list(normalized)
            return normalized or [{k: NOT_AVAILABLE for k in keys}]

        result["Education"] = normalize_obj_list(data.get("Education"), ["College", "Degree", "Specialization", "Grade"])
        result["Projects"] = normalize_obj_list(data.get("Projects"), ["ProjectName", "TechStack", "Description"])
        result["Experience"] = normalize_obj_list(data.get("Experience"), ["Company", "Role", "Duration", "Description"])
        return result
