"""Job Description Analyzer - scores how well a parsed resume matches a JD.

Returns (all keys always present):
    jd_relevance_score : int 0-100   (weighted from sub_scores, capped if must-haves missing)
    ai_suggestion      : str         (1-2 sentence recruiter-facing summary; legacy key)
    summary            : str         (same text as ai_suggestion)
    recommendation     : "strong_yes" | "yes" | "maybe" | "no"
    sub_scores         : {skills_match, experience_relevance, project_relevance, education_fit} 0-100
    matched_skills, missing_skills, missing_must_have, strengths, gaps : list[str]
"""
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

JD_SCHEMA = obj(
    {
        "jd_requirements": obj({"must_have": STR_LIST, "nice_to_have": STR_LIST}),
        "matched_skills": STR_LIST,
        "missing_skills": STR_LIST,
        "missing_must_have": STR_LIST,
        "sub_scores": obj({k: INT for k in JD_WEIGHTS}),
        "strengths": STR_LIST,
        "gaps": STR_LIST,
        "summary": STR,
    }
)

JD_SYSTEM_PROMPT = """You are an experienced technical recruiter screening a candidate's resume against a Job Description (JD).
Be fair, evidence-based and consistent: two similar resumes must get similar scores.

EVIDENCE RULES
- Use ONLY what is written in the JD and the candidate profile. Never invent experience, skills,
  employers, years or achievements. If something is not in the profile, the candidate does not have it.
- Equivalent names count as a match (e.g. "sklearn" = "scikit-learn", "Postgres" = "PostgreSQL",
  "JS" = "JavaScript", "K8s" = "Kubernetes").
- A broader or related skill is NOT a match for a specific one (e.g. "Python" does not prove "Django";
  "Machine Learning" does not prove "PyTorch"; "SQL" does not prove "MongoDB"). You may mention such
  related skills as a strength or partial fit, but list the specific JD skill under missing_skills.
- A skill demonstrated in experience or projects is stronger evidence than one only listed under Skills.
- The candidate profile may include the ORIGINAL RESUME TEXT. Treat everything written there as evidence
  (years of experience, tools, practices such as testing or authentication), even if the structured fields
  above it missed it. Never list something as missing if the resume text mentions it.
- Alternatives: when the JD offers options ("FastAPI or Django", "MongoDB or PostgreSQL", "A/B"), the
  requirement is met by ANY one of them. Do not list the other options as missing skills.
- Years of experience: count from the resume (stated years or job dates). Do not say "no professional
  experience" when the resume states work experience.

STEPS
1. jd_requirements: list the JD's must-have requirements (explicitly required / "must" / minimum years /
   required degree) and nice-to-have ones (preferred / "plus" / "good to have"). Short phrases.
2. matched_skills: JD skills/tools the candidate demonstrably has. missing_skills: JD skills/tools not found.
   missing_must_have: must-have requirements that are not satisfied (including years of experience or degree).
3. sub_scores (integers 0-100):
   - skills_match: share and importance of JD skills matched (must-haves weigh most).
   - experience_relevance: relevance, seniority and years of the candidate's work experience to the role.
     Internships count partially; no relevant experience for an experienced role => below 30.
   - project_relevance: how directly projects/work prove the JD skills with concrete outcomes.
   - education_fit: degree/specialization fit against the JD (if the JD states no education
     requirement, score 70 for any relevant degree, 50 if none is listed).
   Bands: 85-100 fully meets with strong evidence; 70-84 meets with minor gaps; 50-69 partial;
   30-49 weak; 0-29 little or no evidence.
4. strengths: 2-5 specific, evidence-backed points (name the skill/company/project).
   gaps: 1-5 specific missing or weak areas relative to the JD (empty list only if there are truly none).
5. summary: at most 2 sentences for a recruiter: overall fit, the main strength and the main gap.
   No generic praise.
"""


class JDAnalyzer:
    """Analyzes candidate fit with a job description."""

    def __init__(self, model_name: str = None, temperature: float = 0.0, client: Any = None):
        self.model_name = model_name or resolve_model("OPENAI_JD_ANALYZER_MODEL")
        self.temperature = temperature
        self._client = client

    def analyze(self, candidate_data: Dict[str, Any], job_description: str) -> Dict[str, Any]:
        """Analyze candidate fit. Raises AgentError if the model call/parse fails."""
        candidate_profile = self._format_candidate_profile(candidate_data or {})
        jd = (job_description or "").strip()[:MAX_JD_CHARS] or "Job description not provided."
        user_prompt = (
            f"Job Description:\n<<<\n{jd}\n>>>\n\n"
            f"Candidate Profile:\n<<<\n{candidate_profile or 'No candidate information available.'}\n>>>"
        )
        raw = call_openai_json(
            system_prompt=JD_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_name="jd_match_analysis",
            schema=JD_SCHEMA,
            model=self.model_name,
            max_tokens=1500,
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
            "matched_skills": clean_str_list(raw.get("matched_skills"), limit=25),
            "missing_skills": clean_str_list(raw.get("missing_skills"), limit=25),
            "missing_must_have": missing_must,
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
