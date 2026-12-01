"""Job Description Analyzer - scores how well a parsed resume matches a JD.

Returns (all keys always present):
    jd_relevance_score : int 0-100   (weighted from sub_scores, capped if must-haves missing)
    ai_suggestion      : str         (1-2 sentence recruiter-facing summary; legacy key)
    summary            : str         (same text as ai_suggestion)
    recommendation     : "strong_yes" | "yes" | "maybe" | "no"
    sub_scores         : {skills_match, experience_relevance, project_relevance, education_fit} 0-100
    matched_skills, missing_skills, missing_must_have, strengths, gaps : list[str]
"""
import os
from typing import Any, Dict, List

from .output_formatter import (
    INT,
    NOT_AVAILABLE,
    STR,
    STR_LIST,
    call_openai_json,
    clamp_score,
    clean_str,
    clean_str_list,
    obj,
    recommendation_from_score,
    resolve_model,
    weighted_score,
)

MAX_JD_CHARS = 20000

JD_WEIGHTS = {
    "skills_match": 0.40,
    "experience_relevance": 0.30,
    "project_relevance": 0.20,
    "education_fit": 0.10,
}
MUST_HAVE_CAP = 59  # any missing must-have requirement => at most "maybe"

REQUIREMENT_ITEM = obj(
    {
        "requirement": STR,
        "importance": {"type": "string", "enum": ["must_have", "nice_to_have"]},
        "status": {"type": "string", "enum": ["met", "partial", "missing"]},
        "evidence": STR,
    }
)

JD_SCHEMA = obj(
    {
        "requirements": {"type": "array", "items": REQUIREMENT_ITEM},
        "candidate_years_experience": STR,
        "sub_scores": obj({k: INT for k in JD_WEIGHTS}),
        "strengths": STR_LIST,
        "gaps": STR_LIST,
        "summary": STR,
    }
)

JD_SYSTEM_PROMPT = """You are a senior technical recruiter screening a candidate against a Job Description (JD).
Judge like an experienced engineer would: by what the candidate has actually BUILT and DONE, not by keyword matching.
Be fair, evidence-based and consistent: two similar resumes must get similar results.

EVIDENCE RULES
- Use ONLY the JD and the candidate profile (structured fields AND the original resume text). Never invent anything.
- Judge by MEANING. Work that clearly requires a skill proves it, even if the exact JD words are not used. Examples:
  building an LLM / GenAI application or voice agent with the OpenAI or Gemini API proves "integrating AI/LLM APIs";
  building a production FastAPI or Django backend proves "REST API design"; deploying on AWS with Docker proves
  "Docker" and "AWS"; a listed tool in the Skills section counts as at least "partial".
- Equivalent names count as the same skill ("Postgres" = "PostgreSQL", "K8s" = "Kubernetes", "DRF" = "Django REST Framework").
- Alternatives: when the JD offers options ("FastAPI or Django", "MongoDB or PostgreSQL", "A/B"), treat them as ONE
  requirement that is "met" if the candidate has ANY of the options.
- A broader skill does not prove a different specific tool (plain "Python" does not prove "Django"), but it can make
  the requirement "partial".
- Do not mark something "missing" if the resume mentions it anywhere. Use "partial" when the evidence is thin.
- Years of experience: compute from the job dates in the resume relative to TODAY'S DATE given below
  ("Present" means today). Count full-time roles fully and internships at half. A requirement like "2+ years" that the
  candidate nearly meets (for example 1.5 to 2 years) is "partial", not "missing".

STEPS
1. requirements: list EVERY requirement from the JD (must-have = required / "must"; nice-to-have = "good to have" /
   "plus" / preferred). For each: status met / partial / missing, and evidence = a short quote or concrete reference
   from the resume (company, project, skill list) that proves it, or "No evidence in the resume" when missing.
2. candidate_years_experience: e.g. "about 1.7 years (1 year 4 months full-time + 4-month internship)".
3. sub_scores (integers 0-100), consistent with step 1:
   - skills_match: how many JD skills are met (must-haves weigh most; partial counts half).
   - experience_relevance: how relevant and how long the work experience is for THIS role (scope, ownership,
     production impact count, not only years).
   - project_relevance: how directly the projects/work prove the JD skills with real outcomes.
   - education_fit: degree fit (if the JD states no education requirement: 70 for a relevant degree, 50 if none).
   Bands: 85-100 fully meets with strong evidence; 70-84 meets with minor gaps; 50-69 partial; 30-49 weak; 0-29 none.
4. strengths: 2-5 specific, evidence-backed points (name the project/company/skill).
   gaps: only REAL gaps from step 1 (status missing or partial). Never call something a gap if it was "met".
5. summary: at most 2 sentences for a recruiter: overall fit, main strength, main real gap. No generic praise.
"""


class JDAnalyzer:
    """Analyzes candidate fit with a job description."""

    def __init__(self, model_name: str = None, temperature: float = 0.0, client: Any = None):
        # Matching a resume to a JD needs real reasoning (meaning, not keywords): a stronger model by default.
        # About 1-2 US cents per application. Override with OPENAI_JD_ANALYZER_MODEL.
        self.model_name = model_name or (os.getenv("OPENAI_JD_ANALYZER_MODEL") or "").strip() or "gpt-4.1"
        self.temperature = temperature
        self._client = client

    def analyze(self, candidate_data: Dict[str, Any], job_description: str) -> Dict[str, Any]:
        """Analyze candidate fit. Raises AgentError if the model call/parse fails."""
        candidate_profile = self._format_candidate_profile(candidate_data or {})
        jd = (job_description or "").strip()[:MAX_JD_CHARS] or "Job description not provided."
        from datetime import date as _date
        user_prompt = (
            f"TODAY'S DATE: {_date.today().isoformat()}\n\n"
            f"Job Description:\n<<<\n{jd}\n>>>\n\n"
            f"Candidate Profile:\n<<<\n{candidate_profile or 'No candidate information available.'}\n>>>"
        )
        raw = call_openai_json(
            system_prompt=JD_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_name="jd_match_analysis",
            schema=JD_SCHEMA,
            model=self.model_name,
            max_tokens=2500,
            temperature=self.temperature,
            client=self._client,
        )
        return self.normalize(raw)

    @staticmethod
    def normalize(raw: Dict[str, Any]) -> Dict[str, Any]:
        raw = raw if isinstance(raw, dict) else {}
        sub_raw = raw.get("sub_scores") if isinstance(raw.get("sub_scores"), dict) else {}
        sub_scores = {k: clamp_score(sub_raw.get(k)) for k in JD_WEIGHTS}
        score = weighted_score(sub_scores, JD_WEIGHTS)
        reqs = []
        for r in raw.get("requirements") or []:
            if not isinstance(r, dict) or not clean_str(r.get("requirement"), ""):
                continue
            reqs.append({
                "requirement": clean_str(r.get("requirement"), ""),
                "importance": "must_have" if r.get("importance") == "must_have" else "nice_to_have",
                "status": r.get("status") if r.get("status") in ("met", "partial", "missing") else "missing",
                "evidence": clean_str(r.get("evidence"), ""),
            })
        # Years rule (no AI): if the counted experience is below a "N+ years" requirement, it cannot be "met"
        import re as _re
        _yrs = _re.search(r"(\d+(?:\.\d+)?)\s*(?:\+\s*)?years?", clean_str(raw.get("candidate_years_experience"), ""), _re.I)
        if _yrs:
            have = float(_yrs.group(1))
            for r in reqs:
                need = _re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:-\s*\d+\s*)?years?", r["requirement"], _re.I)
                if need and r["status"] == "met" and have < float(need.group(1)):
                    r["status"] = "partial"
                    r["evidence"] = (r["evidence"] + f" (counted about {have:g} years, the JD asks for {need.group(1)}+)").strip()
        # matched / missing lists come from the per-requirement verdicts, so they can never contradict each other
        matched = [r["requirement"] for r in reqs if r["status"] == "met"]
        partial = [r["requirement"] for r in reqs if r["status"] == "partial"]
        missing = [r["requirement"] for r in reqs if r["status"] == "missing"]
        missing_must = [r["requirement"] for r in reqs if r["status"] == "missing" and r["importance"] == "must_have"]
        if not reqs:  # older-format answer: keep the previous behaviour
            matched = clean_str_list(raw.get("matched_skills"), limit=25)
            missing = clean_str_list(raw.get("missing_skills"), limit=25)
            missing_must = clean_str_list(raw.get("missing_must_have"), limit=10)
        if missing_must:
            score = min(score, MUST_HAVE_CAP)
        summary = clean_str(raw.get("summary"), "No summary provided by the model.")
        return {
            "jd_relevance_score": score,
            "ai_suggestion": summary,
            "summary": summary,
            "recommendation": recommendation_from_score(score),
            "sub_scores": sub_scores,
            "matched_skills": matched[:25],
            "partial_skills": partial[:25],
            "missing_skills": missing[:25],
            "missing_must_have": missing_must[:10],
            "requirements": reqs[:30],
            "candidate_years_experience": clean_str(raw.get("candidate_years_experience"), ""),
            "strengths": clean_str_list(raw.get("strengths"), limit=5),
            "gaps": clean_str_list(raw.get("gaps"), limit=5),
        }

    @staticmethod
    def _v(value: Any) -> str:
        text = clean_str(value)
        return "" if text.lower() == NOT_AVAILABLE else text

    def _format_candidate_profile(self, candidate_data: Dict[str, Any]) -> str:
        """Render the full parsed profile (including descriptions) as plain text for the LLM."""
        v = self._v
        parts: List[str] = []

        location = ", ".join(x for x in (v(candidate_data.get("City")), v(candidate_data.get("State")),
                                         v(candidate_data.get("Country"))) if x)
        if location:
            parts.append(f"Location: {location}")

        skills = clean_str_list(candidate_data.get("Skills"))
        parts.append("Skills: " + (", ".join(skills) if skills else "none listed"))

        exp_lines = []
        for exp in candidate_data.get("Experience") or []:
            if not isinstance(exp, dict):
                continue
            head = " | ".join(x for x in (v(exp.get("Role")), v(exp.get("Company")), v(exp.get("Duration"))) if x)
            desc = v(exp.get("Description"))
            if head or desc:
                exp_lines.append(f"- {head}" + (f": {desc}" if desc else ""))
        parts.append("Work Experience:\n" + ("\n".join(exp_lines) if exp_lines else "- none listed"))

        proj_lines = []
        for proj in (candidate_data.get("Projects") or [])[:10]:
            if not isinstance(proj, dict):
                continue
            name, tech, desc = v(proj.get("ProjectName")), v(proj.get("TechStack")), v(proj.get("Description"))
            if name or tech or desc:
                line = f"- {name or 'Project'}"
                if tech:
                    line += f" [{tech}]"
                if desc:
                    line += f": {desc}"
                proj_lines.append(line)
        parts.append("Projects:\n" + ("\n".join(proj_lines) if proj_lines else "- none listed"))

        edu_lines = []
        for edu in candidate_data.get("Education") or []:
            if not isinstance(edu, dict):
                continue
            items = [x for x in (v(edu.get("Degree")), v(edu.get("Specialization")), v(edu.get("College"))) if x]
            grade = v(edu.get("Grade"))
            if items:
                edu_lines.append("- " + ", ".join(items) + (f" (Grade: {grade})" if grade else ""))
        parts.append("Education:\n" + ("\n".join(edu_lines) if edu_lines else "- none listed"))

        for label, key in (("Certifications", "Certifications"), ("Achievements", "Achievements")):
            items = clean_str_list(candidate_data.get(key))
            if items:
                parts.append(f"{label}: " + "; ".join(items))
        raw_text = candidate_data.get("_resume_text")
        if isinstance(raw_text, str) and raw_text.strip():
            parts.append("ORIGINAL RESUME TEXT:\n" + raw_text.strip()[:12000])
        return "\n".join(parts)
