"""Automated extraction accuracy tests using manually labelled sample resumes."""
from datetime import date
from typing import Any

from ai.extraction.cache import ExtractionCache
from ai.extraction.extractor import ResumeExtractor
from ai.providers.base import LLMProvider
from ai.providers.registry import ProviderRegistry
from backend.core.config import Settings


class LabelledModelMock(LLMProvider):
    """Deterministic mock LLM returning structured output derived per sample resume."""

    name = "mock_llm"
    is_cloud = False

    def __init__(self, responses_by_token: dict[str, dict[str, Any]]) -> None:
        self.responses_by_token = responses_by_token

    def generate_json(self, prompt: str, *, schema=None) -> dict[str, Any]:
        for token, payload in self.responses_by_token.items():
            if token in prompt:
                return payload
        raise AssertionError("Unexpected prompt in LabelledModelMock")

    def health_check(self) -> bool:
        return True


SAMPLE_1_PAGES = [
    (
        "Dr. Maya Lin\n"
        "maya.lin@example.org | +1-415-555-0199 | Seattle, WA\n"
        "https://github.com/mayalin\n\n"
        "SKILLS: Python, PyTorch, Kubernetes, Rust, Terraform\n\n"
        "EXPERIENCE:\n"
        "Lead ML Engineer - BioHealth Systems (Jan 2021 - Jan 2024)\n"
        "Led a team of 8 engineers deploying clinical NLP models on AWS EKS using Kubernetes and Python.\n"
        "Reduced inference latency by 42% in production healthcare pipelines.\n"
        "Senior Data Scientist - MedTech Analytics (Jan 2020 - Jul 2022)\n"
        "Built PyTorch diagnostic models and Terraform infrastructure for hospital data lakes.\n"
    ),
    (
        "ML Research Intern - VisionLab (May 2018 - Aug 2018)\n"
        "Trained image segmentation prototypes.\n\n"
        "PROJECTS:\n"
        "Sepsis Early Warning Platform - Architected real-time FHIR streaming API on AWS.\n\n"
        "EDUCATION:\n"
        "M.S. Computer Science, University of Washington, 2019\n\n"
        "CERTIFICATIONS:\n"
        "AWS Certified Machine Learning - Specialty (2022)\n"
    ),
]

SAMPLE_1_GROUND_TRUTH = {
    "full_name": "Dr. Maya Lin",
    "email": "maya.lin@example.org",
    "expected_ft_months": 48,  # Jan 2020..Jan 2024 merged (18m overlap deduplicated)
    "expected_intern_months": 3,
    "expected_gap_count": 1,  # Aug 2018..Jan 2020 applies only to FT, so 0 FT gaps
    "demonstrated_skills": {"Python", "PyTorch", "Kubernetes", "Terraform"},
    "claimed_skills": {"Rust"},
    "certifications": {"AWS Certified Machine Learning - Specialty"},
    "industries": {"Healthcare"},
    "cloud_platforms": {"AWS"},
    "leadership_team_size": 8,
}

SAMPLE_2_PAGES = [
    (
        "Rahul Verma\n"
        "Location: Pune\n"
        "Experience:\n"
        "Backend Engineer at FinPay Corp (2022-01 to 2023-07)\n"
        "Developed FastAPI microservices and PostgreSQL billing schemas.\n"
        "Freelance Consultant at Stealth Startup\n"
        "Advised on API security.\n"
    )
]

SAMPLE_3_PAGES = [
    (
        "Sushil Kumar\n"
        "sushil.k@example.com | Kolkata\n"
        "Education: B.Tech Mechanical Engineering, 2018\n"
        "Certifications: ASNT Level II in UT and RT\n"
        "Experience:\n"
        "QA/QC Inspection Engineer - Offshore Energy Ltd (2019 - 2022)\n"
        "Performed ultrasonic testing (UT) and ASME pressure vessel welding inspection.\n"
        "Tools listed: UT, RT, AutoCAD\n"
    )
]


def _make_extractor(tmp_path, responses):
    settings = Settings(_env_file=None, extraction_cache_dir=tmp_path / "cache", llm_provider="mock_llm")
    registry = ProviderRegistry()
    registry.register(LabelledModelMock(responses))
    return ResumeExtractor(
        settings=settings,
        registry=registry,
        cache=ExtractionCache(tmp_path / "cache"),
        retry_sleep_fn=lambda _s: None,
    )


def test_labelled_sample_1_full_extraction_accuracy(tmp_path):
    mock_payload = {
        "contact": {
            "full_name": "Dr. Maya Lin",
            "email": "maya.lin@example.org",
            "phone": "+1-415-555-0199",
            "location": "Seattle, WA",
            "links": ["https://github.com/mayalin"],
            "evidence": [{"quote": "Dr. Maya Lin", "page_number": 1}],
        },
        "skills": [
            {"name": "Python", "category": "programming", "competency_type": "demonstrated", "evidence": [{"quote": "Python", "page_number": 1}]},
            {"name": "PyTorch", "category": "ml", "competency_type": "demonstrated", "evidence": [{"quote": "PyTorch", "page_number": 1}]},
            {"name": "Kubernetes", "category": "cloud", "competency_type": "demonstrated", "evidence": [{"quote": "Kubernetes", "page_number": 1}]},
            {"name": "Terraform", "category": "iac", "competency_type": "demonstrated", "evidence": [{"quote": "Terraform", "page_number": 1}]},
            {"name": "Rust", "category": "programming", "competency_type": "claimed", "evidence": [{"quote": "Rust", "page_number": 1}]},
        ],
        "experience": [
            {
                "company": "BioHealth Systems",
                "job_title": "Lead ML Engineer",
                "start_date_raw": "Jan 2021",
                "end_date_raw": "Jan 2024",
                "is_current": False,
                "is_internship": False,
                "industry": "Healthcare",
                "responsibilities": ["Led a team of 8 engineers deploying clinical NLP models on AWS EKS using Kubernetes and Python."],
                "tools_used": ["Python", "Kubernetes", "AWS EKS"],
                "evidence": [{"quote": "Lead ML Engineer - BioHealth Systems (Jan 2021 - Jan 2024)", "page_number": 1}],
            },
            {
                "company": "MedTech Analytics",
                "job_title": "Senior Data Scientist",
                "start_date_raw": "Jan 2020",
                "end_date_raw": "Jul 2022",
                "is_current": False,
                "is_internship": False,
                "industry": "Healthcare",
                "responsibilities": ["Built PyTorch diagnostic models and Terraform infrastructure for hospital data lakes."],
                "tools_used": ["PyTorch", "Terraform"],
                "evidence": [{"quote": "Senior Data Scientist - MedTech Analytics (Jan 2020 - Jul 2022)", "page_number": 1}],
            },
            {
                "company": "VisionLab",
                "job_title": "ML Research Intern",
                "start_date_raw": "May 2018",
                "end_date_raw": "Aug 2018",
                "is_current": False,
                "is_internship": True,
                "responsibilities": ["Trained image segmentation prototypes."],
                "tools_used": [],
                "evidence": [{"quote": "ML Research Intern - VisionLab (May 2018 - Aug 2018)", "page_number": 2}],
            },
        ],
        "education": [
            {
                "degree": "M.S.",
                "field_of_study": "Computer Science",
                "institution": "University of Washington",
                "graduation_year": "2019",
                "evidence": [{"quote": "M.S. Computer Science, University of Washington, 2019", "page_number": 2}],
            }
        ],
        "certifications": [
            {
                "name": "AWS Certified Machine Learning - Specialty",
                "issuer": "AWS",
                "year": "2022",
                "evidence": [{"quote": "AWS Certified Machine Learning - Specialty (2022)", "page_number": 2}],
            }
        ],
        "projects": [
            {
                "name": "Sepsis Early Warning Platform",
                "description": "Architected real-time FHIR streaming API on AWS.",
                "technologies": ["AWS", "FHIR"],
                "evidence": [{"quote": "Sepsis Early Warning Platform", "page_number": 2}],
            }
        ],
        "industries": [{"value": "Healthcare", "evidence": [{"quote": "healthcare pipelines", "page_number": 1}]}],
        "tools_and_technologies": [{"value": "PyTorch", "evidence": [{"quote": "PyTorch", "page_number": 1}]}],
        "leadership_experience": [
            {
                "role": "Lead ML Engineer",
                "scope": "Led a team of 8 engineers",
                "team_size": 8,
                "evidence": [{"quote": "Led a team of 8 engineers", "page_number": 1}],
            }
        ],
        "cloud_and_deployment": [
            {
                "platform": "AWS",
                "services_and_tools": ["AWS EKS", "Kubernetes", "Terraform"],
                "description": "Deployed clinical NLP models on AWS EKS",
                "evidence": [{"quote": "deploying clinical NLP models on AWS EKS", "page_number": 1}],
            }
        ],
        "achievements": [
            {
                "value": "Reduced inference latency by 42% in production healthcare pipelines.",
                "evidence": [{"quote": "Reduced inference latency by 42%", "page_number": 1}],
            }
        ],
        "uncertain_items": [],
        "missing_information": [],
    }

    extractor = _make_extractor(tmp_path, {"Dr. Maya Lin": mock_payload})
    profile = extractor.extract(pages=SAMPLE_1_PAGES, reference_date=date(2026, 12, 4))

    assert profile.contact.full_name == SAMPLE_1_GROUND_TRUTH["full_name"]
    assert profile.contact.email == SAMPLE_1_GROUND_TRUTH["email"]
    assert profile.experience_summary.total_full_time_months == SAMPLE_1_GROUND_TRUTH["expected_ft_months"]
    assert profile.experience_summary.total_full_time_years == 4.0
    assert profile.experience_summary.total_internship_months == SAMPLE_1_GROUND_TRUTH["expected_intern_months"]
    assert len(profile.experience_summary.overlapping_periods) == 1
    assert profile.experience_summary.overlapping_periods[0].overlap_months == 18

    demonstrated = {s.name for s in profile.skills if s.competency_type == "demonstrated"}
    claimed = {s.name for s in profile.skills if s.competency_type == "claimed"}
    assert demonstrated == SAMPLE_1_GROUND_TRUTH["demonstrated_skills"]
    assert claimed == SAMPLE_1_GROUND_TRUTH["claimed_skills"]

    assert {c.name for c in profile.certifications} == SAMPLE_1_GROUND_TRUTH["certifications"]
    assert {i.value for i in profile.industries} == SAMPLE_1_GROUND_TRUTH["industries"]
    assert {c.platform for c in profile.cloud_and_deployment} == SAMPLE_1_GROUND_TRUTH["cloud_platforms"]
    assert profile.leadership_experience[0].team_size == SAMPLE_1_GROUND_TRUTH["leadership_team_size"]
    assert profile.education[0].evidence[0].page_number == 2
    assert profile.certifications[0].evidence[0].page_number == 2


def test_labelled_sample_2_distinguishes_missing_dates_and_never_invents(tmp_path):
    mock_payload = {
        "contact": {
            "full_name": "Rahul Verma",
            "email": "N/A",  # placeholder must be stripped to None
            "phone": "unknown",
            "location": "Pune",
            "links": [],
            "evidence": [{"quote": "Rahul Verma", "page_number": 1}],
        },
        "skills": [
            {"name": "FastAPI", "category": "backend", "competency_type": "demonstrated", "evidence": [{"quote": "FastAPI", "page_number": 1}]},
            {"name": "PostgreSQL", "category": "database", "competency_type": "demonstrated", "evidence": [{"quote": "PostgreSQL", "page_number": 1}]},
        ],
        "experience": [
            {
                "company": "FinPay Corp",
                "job_title": "Backend Engineer",
                "start_date_raw": "2022-01",
                "end_date_raw": "2023-07",
                "responsibilities": ["Developed FastAPI microservices and PostgreSQL billing schemas."],
                "tools_used": ["FastAPI", "PostgreSQL"],
                "evidence": [{"quote": "Backend Engineer at FinPay Corp (2022-01 to 2023-07)", "page_number": 1}],
            },
            {
                "company": "Stealth Startup",
                "job_title": "Freelance Consultant",
                "start_date_raw": None,
                "end_date_raw": None,
                "missing_dates": True,
                "responsibilities": ["Advised on API security."],
                "evidence": [{"quote": "Freelance Consultant at Stealth Startup", "page_number": 1}],
            },
        ],
        "education": [],
    }

    extractor = _make_extractor(tmp_path, {"Rahul Verma": mock_payload})
    profile = extractor.extract(pages=SAMPLE_2_PAGES)

    assert profile.contact.email is None
    assert profile.contact.phone is None
    assert profile.experience_summary.total_full_time_months == 18
    assert profile.experience_summary.employment_gaps == []
    assert profile.experience_summary.roles_with_missing_dates == ["Freelance Consultant @ Stealth Startup"]
    assert "contact.email" in profile.missing_information
    assert "education" in profile.missing_information
    assert "employment_dates:Freelance Consultant @ Stealth Startup" in profile.missing_information
    assert any("Missing or invalid employment dates" in flag.reason for flag in profile.uncertain_items)


def test_labelled_sample_3_flags_year_only_dates_and_reclassifies_unsubstantiated_skills(tmp_path):
    mock_payload = {
        "contact": {"full_name": "Sushil Kumar", "email": "sushil.k@example.com", "location": "Kolkata"},
        "skills": [
            {"name": "UT", "category": "ndt", "competency_type": "claimed", "evidence": [{"quote": "ultrasonic testing (UT)", "page_number": 1}]},
            # Model wrongly marked AutoCAD as demonstrated even though it's only in "Tools listed"
            {"name": "AutoCAD", "category": "cad", "competency_type": "demonstrated", "evidence": [{"quote": "AutoCAD", "page_number": 1}]},
        ],
        "experience": [
            {
                "company": "Offshore Energy Ltd",
                "job_title": "QA/QC Inspection Engineer",
                "start_date_raw": "2019",
                "end_date_raw": "2022",
                "industry": "Oil & Gas",
                "responsibilities": ["Performed ultrasonic testing (UT) and ASME pressure vessel welding inspection."],
                "tools_used": ["UT", "ASME"],
                "evidence": [{"quote": "QA/QC Inspection Engineer - Offshore Energy Ltd (2019 - 2022)", "page_number": 1}],
            }
        ],
        "certifications": [
            {"name": "ASNT Level II in UT and RT", "evidence": [{"quote": "ASNT Level II in UT and RT", "page_number": 1}]}
        ],
        "industries": [{"value": "Oil & Gas", "evidence": [{"quote": "Offshore Energy Ltd", "page_number": 1}]}],
    }

    extractor = _make_extractor(tmp_path, {"Sushil Kumar": mock_payload})
    profile = extractor.extract(pages=SAMPLE_3_PAGES)

    by_name = {s.name: s.competency_type for s in profile.skills}
    # UT upgraded from claimed -> demonstrated because it appears in responsibilities/tools
    assert by_name["UT"] == "demonstrated"
    # AutoCAD downgraded from demonstrated -> claimed and flagged as uncertain
    assert by_name["AutoCAD"] == "claimed"
    assert any("Year-only or approximate date range" in f.reason for f in profile.uncertain_items)
    assert any("reclassified as claimed" in f.reason for f in profile.uncertain_items)

