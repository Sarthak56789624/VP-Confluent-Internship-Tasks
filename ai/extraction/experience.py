"""Deterministic date normalization and employment interval experience engine."""
from __future__ import annotations

import re
from datetime import date
from typing import Optional

from ai.extraction.schema import (
    EmploymentEntry,
    EmploymentGap,
    ExperienceSummary,
    OverlapPeriod,
)

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
CURRENT_TOKENS = {"present", "current", "now", "till date", "till now", "ongoing", "to date"}


def normalize_year_month(
    raw: Optional[str],
    *,
    is_end: bool = False,
    reference_date: Optional[date] = None,
) -> tuple[Optional[str], str]:
    """Normalize a raw date string to 'YYYY-MM' and precision ('month'|'year'|'current'|'missing').

    Never invents dates for missing values.
    """
    if not raw or not raw.strip():
        return None, "missing"
    text = raw.strip()
    lower = text.lower()
    ref = reference_date or date.today()

    if is_end and lower in CURRENT_TOKENS:
        return f"{ref.year:04d}-{ref.month:02d}", "current"

    # YYYY-MM or YYYY/MM
    m = re.fullmatch(r"((?:19|20)\d{2})[-/](0?[1-9]|1[0-2])", text)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}", "month"

    # MM/YYYY or MM-YYYY
    m = re.fullmatch(r"(0?[1-9]|1[0-2])[-/]((?:19|20)\d{2})", text)
    if m:
        return f"{int(m.group(2)):04d}-{int(m.group(1)):02d}", "month"

    # Month YYYY (e.g., "Jan 2021", "September 2023")
    m = re.fullmatch(r"([A-Za-z]+)\.?\s*[-,]?\s*((?:19|20)\d{2})", text)
    if m and m.group(1).lower() in MONTH_MAP:
        return f"{int(m.group(2)):04d}-{MONTH_MAP[m.group(1).lower()]:02d}", "month"

    # DD/MM/YYYY or YYYY-MM-DD
    m = re.fullmatch(r"((?:19|20)\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])", text)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}", "month"
    m = re.fullmatch(r"(0?[1-9]|[12]\d|3[01])[-/](0?[1-9]|1[0-2])[-/]((?:19|20)\d{2})", text)
    if m:
        return f"{int(m.group(3)):04d}-{int(m.group(2)):02d}", "month"

    # Year only (YYYY) -> explicitly flagged as year precision
    m = re.fullmatch(r"((?:19|20)\d{2})", text)
    if m:
        month = 12 if is_end else 1
        return f"{int(m.group(1)):04d}-{month:02d}", "year"

    return None, "missing"


def _ym_to_index(ym: str) -> int:
    year, month = map(int, ym.split("-"))
    return year * 12 + (month - 1)


def _index_to_ym(idx: int) -> str:
    year, month_zero = divmod(idx, 12)
    return f"{year:04d}-{month_zero + 1:02d}"


def _merge_intervals(intervals: list[tuple[int, int, str]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted((s, e) for s, e, _ in intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def compute_experience_summary(
    entries: list[EmploymentEntry],
    *,
    reference_date: Optional[date] = None,
    min_gap_months: int = 2,
) -> ExperienceSummary:
    """Deterministically normalize dates, compute non-overlapping months, overlaps, and gaps.

    Distinguishes actual gaps between dated full-time intervals from roles with missing dates.
    """
    ref = reference_date or date.today()
    full_time_intervals: list[tuple[int, int, str]] = []
    internship_months: set[int] = set()
    missing_date_roles: list[str] = []

    for entry in entries:
        label = " @ ".join(p for p in (entry.job_title, entry.company) if p) or "Unnamed role"

        start_ym = entry.start_ym
        start_prec = "month" if start_ym else "missing"
        if not start_ym and entry.start_date_raw:
            start_ym, start_prec = normalize_year_month(
                entry.start_date_raw, is_end=False, reference_date=ref
            )

        end_raw = "Present" if entry.is_current and not entry.end_date_raw else entry.end_date_raw
        end_ym = entry.end_ym
        end_prec = "month" if end_ym else "missing"
        if entry.is_current and not end_ym:
            end_ym, end_prec = normalize_year_month("Present", is_end=True, reference_date=ref)
        elif not end_ym and end_raw:
            end_ym, end_prec = normalize_year_month(end_raw, is_end=True, reference_date=ref)

        entry.start_ym = start_ym
        entry.end_ym = end_ym

        if not start_ym or not end_ym:
            entry.missing_dates = True
            missing_date_roles.append(label)
            continue

        s_idx = _ym_to_index(start_ym)
        e_idx = _ym_to_index(end_ym)
        if e_idx < s_idx:
            entry.date_uncertain = True
            entry.missing_dates = True
            missing_date_roles.append(label)
            continue

        # Inclusive month span when start == end -> 1 month; otherwise end - start (standard tenure)
        effective_end = e_idx + 1 if e_idx == s_idx else e_idx

        if start_prec == "year" or end_prec == "year":
            entry.date_uncertain = True

        if entry.is_internship:
            internship_months.update(range(s_idx, effective_end))
        else:
            full_time_intervals.append((s_idx, effective_end, label))

    # Detect pairwise overlaps among full-time roles
    overlaps: list[OverlapPeriod] = []
    sorted_ft = sorted(full_time_intervals, key=lambda x: (x[0], x[1]))
    for i in range(len(sorted_ft)):
        s1, e1, l1 = sorted_ft[i]
        for j in range(i + 1, len(sorted_ft)):
            s2, e2, l2 = sorted_ft[j]
            ov_s = max(s1, s2)
            ov_e = min(e1, e2)
            if ov_e > ov_s:
                overlaps.append(
                    OverlapPeriod(
                        start_ym=_index_to_ym(ov_s),
                        end_ym=_index_to_ym(ov_e),
                        overlap_months=ov_e - ov_s,
                        roles=[l1, l2],
                    )
                )

    merged_ft = _merge_intervals(full_time_intervals)
    total_ft_months = sum(e - s for s, e in merged_ft)

    # Actual gaps only between consecutive valid full-time intervals
    gaps: list[EmploymentGap] = []
    for idx in range(1, len(merged_ft)):
        prev_end = merged_ft[idx - 1][1]
        next_start = merged_ft[idx][0]
        gap_len = next_start - prev_end
        if gap_len >= min_gap_months:
            gaps.append(
                EmploymentGap(
                    start_ym=_index_to_ym(prev_end),
                    end_ym=_index_to_ym(next_start),
                    duration_months=gap_len,
                )
            )

    total_intern_months = len(internship_months)

    return ExperienceSummary(
        total_full_time_months=total_ft_months,
        total_full_time_years=round(total_ft_months / 12, 1),
        total_internship_months=total_intern_months,
        total_internship_years=round(total_intern_months / 12, 1),
        overlapping_periods=overlaps,
        employment_gaps=gaps,
        roles_with_missing_dates=missing_date_roles,
    )

