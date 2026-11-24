"""Comparator Agent - orchestrates employee comparison (cultural fit) and JD analysis.

``process()`` keeps its legacy contract: it returns the line-based text report that
main.py stores in ``additional_details`` (rendered by the frontend as "Key: value" lines).
``process_structured()`` returns the same information as a dict for callers that want
to persist structured data.
"""
from typing import Any, Dict, List

from .employee_comparator import EmployeeComparator
from .jd_analyzer import JDAnalyzer
from .output_formatter import OutputFormatter, recommendation_from_score


class ComparatorAgent:
    """Compares a candidate with current employees and analyzes JD fit."""

    def __init__(self, employees_data: List[Dict[str, Any]], model_name: str = None, client: Any = None):
        self.employee_comparator = EmployeeComparator(employees_data)
        self.jd_analyzer = JDAnalyzer(model_name=model_name, client=client)
        self.output_formatter = OutputFormatter()

    def process(
        self,
        candidate_data: Dict[str, Any],
        job_description: str,
        additional_info: Dict[str, Any] = None,
    ) -> str:
        """Return the formatted text report (legacy contract used by main.py)."""
        return self.process_structured(candidate_data, job_description, additional_info)["report_text"]

    def process_structured(
        self,
        candidate_data: Dict[str, Any],
        job_description: str,
        additional_info: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        Returns:
            {
              "report_text": str,
              "cultural_fit": {"score": int|None, "recommendation": str|None,
                               "breakdown": {...}, "employee_count": int},
              "jd_analysis": {...JDAnalyzer.analyze() output...} or {"error": str},
            }
        A JD-analysis failure never discards the (deterministic) employee comparison.
        """
        candidate_data = candidate_data or {}
        additional_info = additional_info or {}

        employee_comparison = self._compare_with_employees(candidate_data)

        try:
            jd_analysis = self.jd_analyzer.analyze(candidate_data, job_description)
        except Exception as e:  # noqa: BLE001 - keep the report even if the LLM call fails
            print(f"[WARN] JD analysis failed: {e}")
            jd_analysis = {"error": str(e)[:200]}

        report_text = self.output_formatter.format(candidate_data, employee_comparison, jd_analysis, additional_info)
        score = employee_comparison["cultural_fit_score"]
        return {
            "report_text": report_text,
            "cultural_fit": {
                "score": score,
                "recommendation": recommendation_from_score(score) if score is not None else None,
                "breakdown": employee_comparison["cultural_fit_breakdown"],
                "employee_count": employee_comparison["employee_count"],
            },
            "jd_analysis": jd_analysis,
        }

    def _compare_with_employees(self, candidate_data: Dict[str, Any]) -> Dict[str, Any]:
        ec = self.employee_comparator
        has_employees = bool(ec.employees)
        breakdown = ec.calculate_cultural_fit_breakdown(candidate_data) if has_employees else {}
        return {
            "employee_count": len(ec.employees),
            "location": ec.extract_school_location(candidate_data),
            "education_institute": ec.compare_education_institute(candidate_data),
            "education_specialization": ec.compare_education_specialization(candidate_data),
            "experience_companies": ec.compare_experience_companies(candidate_data),
            "clients": ec.extract_clients(candidate_data),
            "skills": ec.compare_skills(candidate_data),
            "hobbies": ec.compare_hobbies(candidate_data),
            "achievements": ec.compare_achievements(candidate_data),
            "certifications": ec.compare_certifications(candidate_data),
            "languages": ec.compare_languages(candidate_data),
            # None => "not available" instead of a misleading 0 when the org has no employee profiles
            "cultural_fit_score": min(100, sum(breakdown.values())) if has_employees else None,
            "cultural_fit_breakdown": breakdown,
        }
