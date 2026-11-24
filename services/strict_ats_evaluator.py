"""Strict ATS-style evaluator for one resume against one Job Description.

The LLM only extracts evidence and rates each dimension; the overall score, the
mandatory-requirement caps and the final decision are computed deterministically
here so the same evidence always yields the same score.

``evaluate_structured()`` returns:
    overall_score : int 0-100
    sub_scores    : {skill_match, project_validation, experience_accuracy,
                     career_stability, growth_consistency} each 0-100
    mandatory_requirements : [{requirement, met, evidence}]
    mandatory_matched, mandatory_total : int
    missing_mandatory, unvalidated_skills, career_risk_flags,
    experience_gap_analysis, strengths, concerns, justification : list[str]
    final_decision : "Strong Hire" | "Consider" | "Weak Match" | "Reject"
    recommendation : "strong_yes" | "yes" | "maybe" | "no"
    summary        : str
    report_text    : str (legacy plain-text report, same layout as before)

``evaluate()`` keeps the legacy contract and returns ``report_text``.
"""
from typing import Any, Dict, List

from .output_formatter import (
    INT,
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

ATS_WEIGHTS = {
    "skill_match": 0.40,
    "project_validation": 0.25,
    "experience_accuracy": 0.15,
    "career_stability": 0.15,
    "growth_consistency": 0.05,
}
CAP_ANY_MANDATORY_MISSING = 40
CAP_LESS_THAN_HALF_MANDATORY = 30
MAX_CHARS = 30000

ATS_SCHEMA = obj(
    {
        "mandatory_requirements": {
            "type": "array",
            "items": obj({"requirement": STR, "met": {"type": "boolean"}, "evidence": STR}),
        },
        "sub_scores": obj({k: INT for k in ATS_WEIGHTS}),
        "unvalidated_skills": STR_LIST,
        "career_risk_flags": STR_LIST,
        "experience_gap_analysis": STR_LIST,
        "strengths": STR_LIST,
        "concerns": STR_LIST,
        "justification": STR_LIST,
        "summary": STR,
    }
)

STRICT_ATS_SYSTEM_PROMPT = """You are a strict, evidence-only ATS evaluator for a top-tier technology company.
You evaluate ONE candidate resume against ONE Job Description (JD) plus an optional block of
mandatory requirements supplied by the recruiter.

ABSOLUTE RULES
- Use ONLY text present in the JD, the mandatory block and the resume. If something is not explicitly
  written in the resume, the candidate does NOT have it. Never assume, infer or give benefit of the doubt.
- Do not invent requirements that are not in the JD or mandatory block.
- Every claim in strengths / concerns / justification must cite concrete resume or JD facts.

1. MANDATORY REQUIREMENTS
   - Build the list from the recruiter's mandatory block (always included) plus anything the JD marks as
     required / must-have / minimum (skills, years of experience, degree, certification, location, etc.).
     Do NOT list "preferred" / "nice to have" items. If there are none, return an empty list.
   - For each: met = true only if the resume explicitly satisfies it. A skill counts only if the same
     term, an unambiguous acronym or an alternate spelling appears (e.g. "K8s" = "Kubernetes",
     "Postgres" = "PostgreSQL"). Broader or related terms do NOT count ("containers" is not "Kubernetes",
     "Python API framework" is not "FastAPI", "cloud storage" is not "AWS S3").
   - Years of experience: the candidate must meet the minimum (JD "5+ years" and resume shows 4.5 years
     => not met). Count only relevant full-time industry experience; internships, academic or hackathon
     projects count only if the JD explicitly allows them. Missing or vague dates => not met.
   - evidence: quote/paraphrase the resume text that proves it, or "Not found in resume".

2. SUB-SCORES (integers 0-100; bands: 85-100 excellent and proven, 70-84 good, 50-69 partial,
   30-49 weak, 0-29 absent)
   - skill_match: coverage of ALL JD skills/tools/frameworks, mandatory ones weighted most.
   - project_validation: how strongly real work/projects PROVE the JD skills with concrete impact
     (metrics, scale, ownership). Skills only listed under "Skills" earn little here.
   - experience_accuracy: how precisely relevant years and seniority match the JD.
   - career_stability: average tenure (<1 year repeated = high risk; 1-1.5 years = medium;
     2+ years = stable), 3+ jobs in the last 3 years, unexplained gaps (penalize). For a fresher with
     no work history, score 50 (neutral) and say so in experience_gap_analysis.
   - growth_consistency: clear progression of title and scope; penalize title inflation or random
     domain shifts. Fresher with no history: 50.

3. LISTS
   - unvalidated_skills: JD-relevant skills listed in the resume but not demonstrated in any
     project or job.
   - career_risk_flags: job-hopping, gaps, inconsistent dates, title inflation, domain shifts.
   - experience_gap_analysis: brief factual notes about timeline gaps, missing dates, overlaps.
   - strengths: 0-5 evidence-backed points. concerns: 0-6 evidence-backed points.
   - justification: 3-6 purely factual bullets (matched/missing skills, proof strength, years, stability).
     No encouragement, no hedging language.
   - summary: 1-2 sentence factual verdict.
Use empty lists where nothing applies; never write "None" as a list item.
"""


def decision_from_score(score: int) -> str:
    if score >= 80:
        return "Strong Hire"
    if score >= 60:
        return "Consider"
    if score >= 40:
        return "Weak Match"
    return "Reject"


class StrictATSEvaluator:
    """Strict ATS evaluator for JD vs Resume using OpenAI structured outputs."""

    def __init__(self, model_name: str = None, temperature: float = 0.0, client: Any = None) -> None:
        self.model_name = model_name or resolve_model("OPENAI_STRICT_ATS_MODEL")
        self.temperature = temperature
        self._client = client

    def evaluate(self, job_description: str, candidate_resume: str, mandatory_text: str = "") -> str:
        """Legacy API: returns the plain-text report (see module docstring)."""
        return self.evaluate_structured(job_description, candidate_resume, mandatory_text)["report_text"]

    def evaluate_structured(
        self, job_description: str, candidate_resume: str, mandatory_text: str = ""
    ) -> Dict[str, Any]:
        """Run the evaluation. Raises AgentError if the model call/parse fails."""
        if not (candidate_resume or "").strip():
            raise ValueError("candidate_resume is empty")
        user_prompt = (
            f"Job Description:\n<<<\n{(job_description or 'Not provided').strip()[:MAX_CHARS]}\n>>>\n\n"
            f"Mandatory Requirements / Constraints (from recruiter):\n<<<\n"
            f"{(mandatory_text or 'None provided').strip()[:5000]}\n>>>\n\n"
            f"Candidate Resume:\n<<<\n{candidate_resume.strip()[:MAX_CHARS]}\n>>>"
        )
        raw = call_openai_json(
            system_prompt=STRICT_ATS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_name="strict_ats_evaluation",
            schema=ATS_SCHEMA,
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
        sub_scores = {k: clamp_score(sub_raw.get(k)) for k in ATS_WEIGHTS}

        reqs: List[Dict[str, Any]] = []
        for item in raw.get("mandatory_requirements") or []:
            if not isinstance(item, dict):
                continue
            requirement = clean_str(item.get("requirement"))
            if not requirement:
                continue
            met = item.get("met")
            if isinstance(met, str):
                met = met.strip().lower() in {"true", "yes", "met"}
            reqs.append({
                "requirement": requirement,
                "met": bool(met),
                "evidence": clean_str(item.get("evidence"), "Not found in resume"),
            })
        total = len(reqs)
        matched = sum(1 for r in reqs if r["met"])
        missing = [r["requirement"] for r in reqs if not r["met"]]

        score = weighted_score(sub_scores, ATS_WEIGHTS)
        if total and matched * 2 < total:
            score = min(score, CAP_LESS_THAN_HALF_MANDATORY)
        elif missing:
            score = min(score, CAP_ANY_MANDATORY_MISSING)

        result = {
            "overall_score": score,
            "sub_scores": sub_scores,
            "mandatory_requirements": reqs,
            "mandatory_matched": matched,
            "mandatory_total": total,
            "missing_mandatory": missing,
            "unvalidated_skills": clean_str_list(raw.get("unvalidated_skills"), limit=20),
            "career_risk_flags": clean_str_list(raw.get("career_risk_flags"), limit=10),
            "experience_gap_analysis": clean_str_list(raw.get("experience_gap_analysis"), limit=10),
            "strengths": clean_str_list(raw.get("strengths"), limit=5),
            "concerns": clean_str_list(raw.get("concerns"), limit=6),
            "justification": clean_str_list(raw.get("justification"), limit=6),
            "final_decision": decision_from_score(score),
            "recommendation": recommendation_from_score(score),
            "summary": clean_str(raw.get("summary"), "No summary provided by the model."),
        }
        result["report_text"] = StrictATSEvaluator.render_text(result)
        return result

    @staticmethod
    def render_text(r: Dict[str, Any]) -> str:
        """Plain-text report in the legacy layout."""
        def bullets(items: List[str]) -> List[str]:
            return [f"- {i}" for i in items] if items else ["None"]

        s = r["sub_scores"]
        lines = [
            f"Overall Match Score: {r['overall_score']}%",
            "",
            f"Skill Match Score: {s['skill_match']}%",
            f"Project Validation Score: {s['project_validation']}%",
            f"Experience Accuracy Score: {s['experience_accuracy']}%",
            f"Career Stability Score: {s['career_stability']}%",
            f"Growth Consistency Score: {s['growth_consistency']}%",
            "",
            f"Mandatory Skills Matched: {r['mandatory_matched']} / {r['mandatory_total']}",
            "Missing Mandatory Skills:",
            *bullets(r["missing_mandatory"]),
            "",
            "Unvalidated Skills (Listed but Not Proven in Projects/Experience):",
            *bullets(r["unvalidated_skills"]),
            "",
            "Career Risk Flags:",
            *bullets(r["career_risk_flags"]),
            "",
            "Experience Gap Analysis:",
            *bullets(r["experience_gap_analysis"]),
            "",
            "Final Hiring Decision:",
            r["final_decision"],
            "",
            "Strict Justification:",
            *bullets(r["justification"] or [r["summary"]]),
        ]
        return "\n".join(lines)
