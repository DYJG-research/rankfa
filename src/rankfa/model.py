"""Core implementation of RankFA.

RankFA aggregates judgments from multiple evaluators without using ground-truth
annotations to estimate the transformation, factor model, or judge weights.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.exceptions import ConvergenceWarning


def _validate_judgments(frame: pd.DataFrame, *, min_judges: int = 2) -> np.ndarray:
    """Validate a judgment matrix and return a floating-point NumPy array."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("judgments must be provided as a pandas DataFrame")
    values = frame.to_numpy(dtype=float)
    if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] < min_judges:
        raise ValueError(
            f"RankFA requires at least 3 observations and {min_judges} judges"
        )
    if not np.isfinite(values).all():
        raise ValueError("judgment matrix contains missing or non-finite values")
    standard_deviation = values.std(axis=0, ddof=1)
    if np.any(standard_deviation <= 0.0):
        columns = frame.columns[np.flatnonzero(standard_deviation <= 0.0)].tolist()
        raise ValueError(f"constant judge columns are not identifiable: {columns}")
    return values


def _orient_loadings(loadings: np.ndarray) -> np.ndarray:
    """Resolve one-factor sign indeterminacy by orienting the anchor loading positive."""
    oriented = np.asarray(loadings, dtype=float).copy()
    absolute = np.abs(oriented)
    anchor = int(np.flatnonzero(absolute == absolute.max())[0])
    if oriented[anchor] < 0.0:
        oriented *= -1.0
    return oriented


@dataclass(frozen=True)
class EmpiricalMidDistribution:
    """Empirical within-judge mid-distribution transformation.

    For a reference sample of size n, the transformed value equals the
    proportion of reference outputs strictly below x plus one half of the
    proportion equal to x. Equal outputs therefore receive equal transformed
    values.
    """

    judges: tuple[str, ...]
    sorted_reference: tuple[np.ndarray, ...]
    n_reference: int

    @classmethod
    def fit(cls, judgments: pd.DataFrame) -> "EmpiricalMidDistribution":
        values = _validate_judgments(judgments)
        return cls(
            judges=tuple(map(str, judgments.columns)),
            sorted_reference=tuple(
                np.sort(values[:, j]) for j in range(values.shape[1])
            ),
            n_reference=int(values.shape[0]),
        )

    def transform(self, judgments: pd.DataFrame) -> pd.DataFrame:
        columns = tuple(map(str, judgments.columns))
        if columns != self.judges:
            raise ValueError(
                "judge columns and their order must match the fitted transformation"
            )
        values = judgments.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("target judgments contain missing or non-finite values")

        transformed = np.empty_like(values, dtype=float)
        denominator = float(self.n_reference)
        for j, reference in enumerate(self.sorted_reference):
            left = np.searchsorted(reference, values[:, j], side="left")
            right = np.searchsorted(reference, values[:, j], side="right")
            transformed[:, j] = (left + 0.5 * (right - left)) / denominator

        return pd.DataFrame(
            transformed,
            columns=self.judges,
            index=judgments.index,
        )


@dataclass(frozen=True)
class RankFA:
    """Fitted RankFA aggregation model."""

    judges: tuple[str, ...]
    rank_transform: EmpiricalMidDistribution
    rank_mean: np.ndarray
    rank_std: np.ndarray
    loadings: np.ndarray
    residual_variances: np.ndarray
    stabilized_residual_variances: np.ndarray
    weights: np.ndarray
    diagnostics: dict[str, Any]

    @classmethod
    def fit(
        cls,
        judgments: pd.DataFrame,
        *,
        tolerance: float = 1e-5,
        max_iterations: int = 2000,
        residual_variance_floor: float = 1e-6,
    ) -> "RankFA":
        """Estimate RankFA from an observation-by-judge judgment matrix.

        Ground-truth labels are neither accepted nor used by this method.
        """
        if tolerance <= 0:
            raise ValueError("tolerance must be positive")
        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if residual_variance_floor <= 0:
            raise ValueError("residual_variance_floor must be positive")

        rank_transform = EmpiricalMidDistribution.fit(judgments)
        ranks = rank_transform.transform(judgments).to_numpy(dtype=float)
        rank_mean = ranks.mean(axis=0)
        rank_std = ranks.std(axis=0, ddof=1)
        if np.any(rank_std <= 0.0):
            raise ValueError("rank transformation produced an unidentifiable judge column")

        standardized = (ranks - rank_mean) / rank_std
        estimator = FactorAnalysis(
            n_components=1,
            svd_method="lapack",
            tol=float(tolerance),
            max_iter=int(max_iterations),
            random_state=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            estimator.fit(standardized)

        loadings = _orient_loadings(estimator.components_[0])
        residual_variances = np.asarray(estimator.noise_variance_, dtype=float)
        stabilized = np.maximum(residual_variances, residual_variance_floor)

        positive_loadings = np.maximum(loadings, 0.0)
        raw_weights = positive_loadings / stabilized
        if not np.isfinite(raw_weights).all() or raw_weights.sum() <= 0.0:
            raise RuntimeError("no finite positive RankFA judge weight is available")
        weights = raw_weights / raw_weights.sum()

        diagnostics = {
            "iterations": int(estimator.n_iter_),
            "converged_before_limit": bool(estimator.n_iter_ < max_iterations),
            "final_log_likelihood": float(estimator.loglike_[-1]),
            "n_observations": int(judgments.shape[0]),
            "n_judges": int(judgments.shape[1]),
            "residual_variance_floor": float(residual_variance_floor),
        }

        return cls(
            judges=tuple(map(str, judgments.columns)),
            rank_transform=rank_transform,
            rank_mean=rank_mean,
            rank_std=rank_std,
            loadings=loadings,
            residual_variances=residual_variances,
            stabilized_residual_variances=stabilized,
            weights=weights,
            diagnostics=diagnostics,
        )

    def transform(self, judgments: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted within-judge rank transformation."""
        return self.rank_transform.transform(judgments)

    def score(self, judgments: pd.DataFrame) -> np.ndarray:
        """Aggregate judgments using the fitted RankFA weights."""
        ranks = self.transform(judgments).to_numpy(dtype=float)
        return ranks @ self.weights

    def reference_score(self, raw_value: float) -> float:
        """Aggregate the same raw reference value across all judges.

        This helper is useful when a task uses a distinguished encoded value.
        For ReIFE-style pairwise encoding, raw value 0.5 denotes an
        order-inconsistent outcome and the corresponding aggregate decision
        reference is estimated from the same estimation data.
        """
        reference = pd.DataFrame(
            np.full((1, len(self.judges)), float(raw_value)),
            columns=self.judges,
        )
        return float(self.score(reference)[0])

    def weight_table(self) -> pd.DataFrame:
        """Return the fitted RankFA parameters for each judge."""
        return pd.DataFrame(
            {
                "judge": self.judges,
                "factor_loading": self.loadings,
                "residual_variance": self.residual_variances,
                "stabilized_residual_variance": self.stabilized_residual_variances,
                "weight": self.weights,
            }
        )
