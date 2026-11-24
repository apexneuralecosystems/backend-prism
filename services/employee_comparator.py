"""Employee Comparator Module - deterministic comparison of a candidate with current employees.

No LLM is used here: the cultural-fit score is a transparent, rule-based overlap score
(0-100) between the candidate's parsed resume and the parsed resumes of the org's employees.
Return shapes of the public ``compare_*`` methods are unchanged (tuples consumed by
ComparatorAgent / OutputFormatter).
"""
from typing import Any, Dict, List, Set, Tuple
import re

PLACEHOLDER = "info not available in resume"
_EMPTY_MARKERS = {PLACEHOLDER, "not mentioned", "n/a", "na", "none", "null", "no"}

# Cultural fit weights (sum = 100)
CULTURAL_FIT_WEIGHTS = {
    "education_institute": 20,
    "education_specialization": 20,
    "skills_overlap": 30,
    "previous_company": 10,
    "languages": 10,
    "certifications": 10,
}


class EmployeeComparator:
    """Compares candidate profile with existing employees."""

    def __init__(self, employees_data: List[Dict[str, Any]]):
        self.employees = [e for e in (employees_data or []) if isinstance(e, dict)]

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_empty(value: Any) -> bool:
        return value is None or not str(value).strip() or str(value).strip().lower() in _EMPTY_MARKERS

    def _clean(self, value: Any) -> str:
        return "" if self._is_empty(value) else str(value).strip()

    def _clean_list(self, values: Any) -> List[str]:
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            return []
        out, seen = [], set()
        for v in values:
            if isinstance(v, (dict, list)) or self._is_empty(v):
                continue
            text = str(v).strip()
            if text.lower() not in seen:
                seen.add(text.lower())
                out.append(text)
        return out

    def _dict_list(self, values: Any) -> List[Dict[str, Any]]:
        return [v for v in values if isinstance(v, dict)] if isinstance(values, list) else []

    def _emp_name(self, emp: Dict[str, Any]) -> str:
        return self._clean(emp.get("Name")) or "Unnamed employee"

    def normalize_text(self, text: Any) -> str:
        """Normalize text for comparison (lowercase, collapse spaces); placeholders -> ''."""
        if self._is_empty(text):
            return ""
        return re.sub(r"\s+", " ", str(text).lower().strip())

    # ------------------------------------------------------------------ #
    # comparisons (public API, shapes unchanged)
    # ------------------------------------------------------------------ #
    def extract_school_location(self, candidate_data: Dict[str, Any]) -> str:
        """Return "City, State" (or whichever is known), else "Not mentioned"."""
        city = self._clean(candidate_data.get("City"))
        state = self._clean(candidate_data.get("State"))
        if city and state:
            return f"{city}, {state}"
        return city or state or "Not mentioned"

    def _primary(self, candidate_data: Dict[str, Any], key: str) -> str:
        for edu in self._dict_list(candidate_data.get("Education")):
            value = self._clean(edu.get(key))
            if value:
                return value
        return ""

    def compare_education_institute(self, candidate_data: Dict[str, Any]) -> tuple:
        """Returns: (candidate_institute, matching_employees_str_or_"No", note)."""
        candidate_colleges = [
            self.normalize_text(e.get("College")) for e in self._dict_list(candidate_data.get("Education"))
        ]
        candidate_colleges = [c for c in candidate_colleges if c]
        primary_college = self._primary(candidate_data, "College")
        if not candidate_colleges or not primary_college:
            return ("Not mentioned", "No", "")

        matching, same_uni = [], []
        for emp in self.employees:
            name = self._emp_name(emp)
            for edu in self._dict_list(emp.get("Education")):
                emp_college = self.normalize_text(edu.get("College"))
                if not emp_college:
                    continue
                for cand in candidate_colleges:
                    if emp_college == cand:
                        if name not in matching:
                            matching.append(name)
                    elif self._is_same_university(emp_college, cand) and name not in same_uni:
                        same_uni.append(name)
        same_uni = [n for n in same_uni if n not in matching]

        note = f"Same university, different branch: {', '.join(same_uni)}" if same_uni else ""
        if matching:
            return (primary_college, ", ".join(matching), note)
        return (primary_college, "No", note)

    def _is_same_university(self, college1: str, college2: str) -> bool:
        """Same university family, different campus/branch (e.g. 'IIT Delhi' vs 'IIT Bombay')."""
        uni1 = re.sub(r",.*$", "", college1).strip()
        uni2 = re.sub(r",.*$", "", college2).strip()
        for uni in ("vit", "vellore institute", "iit", "nit", "bits", "iiit", "amity", "manipal", "srm"):
            pattern = rf"\b{re.escape(uni)}\b"
            if re.search(pattern, uni1) and re.search(pattern, uni2):
                return True
        return False

    def compare_education_specialization(self, candidate_data: Dict[str, Any]) -> tuple:
        """Returns: (candidate_spec, "Emp (Spec), ..." or "No")."""
        candidate_specs = [
            self.normalize_text(e.get("Specialization")) for e in self._dict_list(candidate_data.get("Education"))
        ]
        candidate_specs = [s for s in candidate_specs if s]
        primary_spec = self._primary(candidate_data, "Specialization")
        if not candidate_specs or not primary_spec:
            return ("Not mentioned", "No")

        matches, matched_names = [], set()
        for emp in self.employees:
            name = self._emp_name(emp)
            for edu in self._dict_list(emp.get("Education")):
                emp_spec = self._clean(edu.get("Specialization"))
                emp_norm = self.normalize_text(emp_spec)
                if not emp_norm or name in matched_names:
                    continue
                if any(emp_norm == c or self._is_related_specialization(emp_norm, c) for c in candidate_specs):
                    matched_names.add(name)
                    matches.append(f"{name} ({emp_spec})")
        return (primary_spec, ", ".join(matches) if matches else "No")

    def _is_related_specialization(self, spec1: str, spec2: str) -> bool:
        """Both specializations belong to the same family (computing, electronics, ...)."""
        families = [
            ["artificial intelligence", "machine learning", "deep learning", "data science",
             "computer science", "cse", "information technology", "software", "computer engineering",
             r"\bai\b", r"\bml\b", r"\bit\b", r"\bcs\b"],
            ["electronics", "ece", "electrical", "eee", "instrumentation", "telecommunication"],
            ["mechanical", "production", "automobile", "aerospace"],
            ["business", "management", "mba", "finance", "marketing", "commerce"],
        ]
        for fam in families:
            if any(re.search(k, spec1) for k in fam) and any(re.search(k, spec2) for k in fam):
                return True
        return False

    def compare_experience_companies(self, candidate_data: Dict[str, Any]) -> tuple:
        """Returns: (candidate_companies_str, matching_employees_str_or_"No")."""
        companies = [self._clean(e.get("Company")) for e in self._dict_list(candidate_data.get("Experience"))]
        companies = [c for c in companies if c]
        if not companies:
            return ("Not mentioned", "No")
        cand_norm = {self.normalize_text(c) for c in companies}

        matching = []
        for emp in self.employees:
            name = self._emp_name(emp)
            for exp in self._dict_list(emp.get("Experience")):
                if self.normalize_text(exp.get("Company")) in cand_norm and name not in matching:
                    matching.append(name)
        return (", ".join(dict.fromkeys(companies)), ", ".join(matching) if matching else "No")

    def extract_clients(self, candidate_data: Dict[str, Any]) -> tuple:
        """Clients named as 'Client: X' in experience descriptions. Returns (clients_str, common_str)."""
        clients = []
        for exp in self._dict_list(candidate_data.get("Experience")):
            desc = self._clean(exp.get("Description"))
            for m in re.finditer(r"[Cc]lients?\s*[:\-]\s*([A-Z][A-Za-z0-9&.\- ]{1,60})", desc):
                name = m.group(1).strip(" .-")
                if name and name not in clients:
                    clients.append(name)
        if not clients:
            return ("Not mentioned", "No")

        common = []
        for emp in self.employees:
            for exp in self._dict_list(emp.get("Experience")):
                desc = self.normalize_text(exp.get("Description"))
                for client in clients:
                    if desc and re.search(rf"\b{re.escape(self.normalize_text(client))}\b", desc) and client not in common:
                        common.append(client)
        return (", ".join(clients), ", ".join(common) if common else "No")

    def _employee_values(self, key: str) -> Set[str]:
        values: Set[str] = set()
        for emp in self.employees:
            for v in self._clean_list(emp.get(key)):
                norm = self.normalize_text(v)
                if norm:
                    values.add(norm)
        return values

    def compare_skills(self, candidate_data: Dict[str, Any]) -> tuple:
        """Returns: (common_skills or ["No"], unique_skills)."""
        candidate_skills = self._clean_list(candidate_data.get("Skills"))
        all_emp = self._employee_values("Skills")
        common, unique = [], []
        for skill in candidate_skills:
            norm = self.normalize_text(skill)
            if norm in all_emp:
                common.append(skill)
            elif not self._is_similar_skill(norm, all_emp):
                unique.append(skill)
        return (common if common else ["No"], unique)

    def _is_similar_skill(self, skill: str, skill_set: Set[str]) -> bool:
        """True if an employee has a known alias/variant of this skill."""
        variations = {
            "python": ["python3", "python 3"],
            "javascript": ["js", "node.js", "nodejs"],
            "react": ["reactjs", "react.js"],
            "postgresql": ["postgres"],
            "mongodb": ["mongo"],
            "aws": ["amazon web services"],
            "kubernetes": ["k8s"],
            "scikit-learn": ["sklearn"],
            "machine learning": ["ml"],
            "deep learning": ["dl"],
        }
        for base, variants in variations.items():
            group = {base, *variants}
            if skill in group and any(s in group for s in skill_set):
                return True
        return False

    def _compare_simple(self, candidate_values: List[str], key: str, empty_marker: str) -> tuple:
        all_emp = self._employee_values(key)
        common, unique = [], []
        for value in candidate_values:
            (common if self.normalize_text(value) in all_emp else unique).append(value)
        return (common if common else [empty_marker], unique)

    def compare_hobbies(self, candidate_data: Dict[str, Any]) -> tuple:
        return self._compare_simple(self._clean_list(candidate_data.get("Activities_Hobbies")), "Activities_Hobbies", "No")

    def compare_achievements(self, candidate_data: Dict[str, Any]) -> tuple:
        """External/individual achievements only (project/work items excluded)."""
        work_words = ("project", "developed", "built", "created", "implemented")
        cand = [a for a in self._clean_list(candidate_data.get("Achievements"))
                if not any(w in a.lower() for w in work_words)]
        return self._compare_simple(cand, "Achievements", "No")

    def compare_certifications(self, candidate_data: Dict[str, Any]) -> tuple:
        return self._compare_simple(self._clean_list(candidate_data.get("Certifications")), "Certifications", "No")

    def compare_languages(self, candidate_data: Dict[str, Any]) -> tuple:
        langs = self._clean_list(candidate_data.get("Languages"))
        if not langs:
            return (["Not mentioned"], [])
        return self._compare_simple(langs, "Languages", "Not mentioned")

    # ------------------------------------------------------------------ #
    # cultural fit
    # ------------------------------------------------------------------ #
    def calculate_cultural_fit_breakdown(self, candidate_data: Dict[str, Any]) -> Dict[str, int]:
        """Points earned per factor (max per factor = CULTURAL_FIT_WEIGHTS)."""
        w = CULTURAL_FIT_WEIGHTS
        b = {k: 0 for k in w}
        if not self.employees:
            return b

        _, inst_matches, inst_note = self.compare_education_institute(candidate_data)
        if inst_matches and inst_matches != "No":
            b["education_institute"] = w["education_institute"]
        elif inst_note:  # same university, different campus/branch
            b["education_institute"] = w["education_institute"] // 2

        _, spec_matches = self.compare_education_specialization(candidate_data)
        if spec_matches and spec_matches != "No":
            b["education_specialization"] = w["education_specialization"]

        cand_skills = self._clean_list(candidate_data.get("Skills"))
        common_skills, _ = self.compare_skills(candidate_data)
        if cand_skills and common_skills != ["No"]:
            b["skills_overlap"] = min(w["skills_overlap"], round(len(common_skills) / len(cand_skills) * w["skills_overlap"]))

        _, exp_matches = self.compare_experience_companies(candidate_data)
        if exp_matches and exp_matches != "No":
            b["previous_company"] = w["previous_company"]

        common_langs, _ = self.compare_languages(candidate_data)
        if common_langs != ["Not mentioned"]:
            b["languages"] = min(w["languages"], len(common_langs) * 5)

        common_certs, _ = self.compare_certifications(candidate_data)
        if common_certs != ["No"]:
            b["certifications"] = min(w["certifications"], len(common_certs) * 5)
        return b

    def calculate_cultural_fit_score(self, candidate_data: Dict[str, Any]) -> int:
        """Cultural fit score 0-100 (0 when there are no employee profiles)."""
        return min(100, sum(self.calculate_cultural_fit_breakdown(candidate_data).values()))
