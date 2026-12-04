# Phase 7: Candidate Ranking & Recommendation Engine

## Architecture (`ai/ranking/`)
- [ai/ranking/models.py](../ai/ranking/models.py) — `RankingWeights`, `CandidateFeatureVector` (non-protected features only), `ScoreComponent`, `RankedCandidate`, `CandidateComparisonResult`, and `SCORE_DISCLAIMER`.
- [ai/ranking/scorers.py](../ai/ranking/scorers.py) — Modular `BaseCandidateRanker` interface with `WeightedLinearRanker` (deterministic weighted sum) and `LearningToRankAdapter` (supervised LTR hook with automatic fallback).
- [ai/ranking/engine.py](../ai/ranking/engine.py) — `CandidateRankingEngine`:
  1. Applies `mandatory` & `excluded` filters **before** preference ranking.
  2. Computes non-protected scores across skills (demonstrated > claimed), experience, projects, domain, certifications, and semantic similarity.
  3. Places candidates with unmet mandatory filters into `needs_human_clarification` (never auto-rejected).
  4. Emits transparent `score_breakdown`, grounded `explanation`, `missing_information`, `uncertain_items`, and candidate-to-candidate `comparison`.

## Responsible Recruitment & Human Review
- Protected attributes (`PROTECTED_CHARACTERISTICS`) are stripped from features and rejected by `PUT /api/v1/ranking/weights`.
- Relevance scores (`relevance_index` 0–100) are explicitly labeled as criteria-alignment indexes, never hiring probabilities.
- HR review decisions (`shortlisted`, `hold`, `interviewed`, `declined_by_hr`) are recorded via `POST /api/v1/ranking/reviews` (`hr_reviews` table, migration `0006`).

