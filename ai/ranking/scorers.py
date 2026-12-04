"""Modular ranking strategies supporting weighted scoring and supervised LTR plugins."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol

from ai.ranking.models import CandidateFeatureVector, RankingWeights


class SupervisedRankerModel(Protocol):
    """Protocol for future sklearn / LightGBM / XGBoost Learning-to-Rank models."""

    def predict(self, feature_rows: list[list[float]]) -> list[float]:
        ...


class BaseCandidateRanker(ABC):
    """Pluggable scoring strategy interface."""

    name: str = "base"

    @abstractmethod
    def score_candidates(
        self,
        features: list[CandidateFeatureVector],
        weights: RankingWeights,
    ) -> list[float]:
        """Return relevance index in [0.0, 100.0] for each candidate feature vector."""


class WeightedLinearRanker(BaseCandidateRanker):
    """Transparent, deterministic weighted-criteria ranker."""

    name = "weighted_linear"

    def score_candidates(
        self,
        features: list[CandidateFeatureVector],
        weights: RankingWeights,
    ) -> list[float]:
        norm = weights.normalized()
        scores: list[float] = []
        for feat in features:
            raw_sum = (
                norm["skills"] * feat.skills_score
                + norm["experience"] * feat.experience_score
                + norm["projects"] * feat.projects_score
                + norm["domain"] * feat.domain_score
                + norm["certifications"] * feat.certifications_score
                + norm["semantic_similarity"] * feat.semantic_score
            )
            # Mandatory conditions always gate preference ranking cleanly
            index_0_100 = round(max(0.0, min(1.0, raw_sum)) * 100.0, 2)
            scores.append(index_0_100)
        return scores


class LearningToRankAdapter(BaseCandidateRanker):
    """Modular adapter allowing a supervised LTR model when trained, with weighted fallback."""

    name = "learning_to_rank"

    def __init__(
        self,
        model: SupervisedRankerModel | None = None,
        *,
        fallback: BaseCandidateRanker | None = None,
    ) -> None:
        self._model = model
        self._fallback = fallback or WeightedLinearRanker()

    @property
    def is_trained(self) -> bool:
        return self._model is not None

    def attach_model(self, model: SupervisedRankerModel) -> None:
        """Attach a trained supervised LTR model at runtime."""
        self._model = model

    def score_candidates(
        self,
        features: list[CandidateFeatureVector],
        weights: RankingWeights,
    ) -> list[float]:
        if not features:
            return []
        if self._model is None:
            return self._fallback.score_candidates(features, weights)

        matrix = [f.to_numeric_features() for f in features]
        preds = [float(p) for p in self._model.predict(matrix)]
        if len(preds) != len(features):
            return self._fallback.score_candidates(features, weights)
        return [round(max(0.0, min(100.0, p)), 2) for p in preds]

