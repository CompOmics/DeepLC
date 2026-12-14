"""
Calibration that fits a new LC-setup readout directly in the head's low-rank space.

A multitask model with a ``FactorHead`` predicts every setup as an affine function of one
shared projection, ``pred[:, j] = (projection . embedding[j]) * scale[j] + shift[j]``. A new
setup is therefore fully described by one weight vector over that projection and an offset.
:class:`LatentIRLSCalibration` fits those directly on the reference under an absolute-error
loss, shrunk toward the pretrained setup that already correlates best with the reference.
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.linear_model import RidgeCV  # type: ignore[import]

from deeplc._factored import FactoredPredictionMatrix
from deeplc.calibration.multihead import (
    MultiHeadCalibration,
    _count_distinct_rows,
    _rank_heads_by_correlation,
)
from deeplc.exceptions import CalibrationError

LOGGER = logging.getLogger(__name__)


def _factors(source) -> FactoredPredictionMatrix:
    """Return the low-rank factors behind a source, or raise when it has none."""
    if isinstance(source, FactoredPredictionMatrix):
        return source
    factored = getattr(source, "factored", None)
    if callable(factored):
        source = factored()
    if not isinstance(source, FactoredPredictionMatrix):
        raise CalibrationError(
            "LatentIRLSCalibration needs the low-rank factors of a multitask model: pass the "
            "FactoredPredictionMatrix that predict(..., return_matrix=True) returns, not a "
            "dense matrix. Single-task models and dense matrices are calibrated with "
            "MultiHeadRidgeCalibration or MultiHeadSplineCalibration."
        )
    return source


def _l1_line(x: np.ndarray, y: np.ndarray, n_iterations: int = 10) -> tuple[float, float]:
    """Slope and intercept of ``y = slope * x + intercept`` under an absolute-error loss."""
    floor = max(1e-3, 0.005 * float(np.std(y)))
    design = np.column_stack([x, np.ones_like(x)])
    ridge = np.diag([1e-6, 0.0])
    solution = np.linalg.lstsq(design, y, rcond=None)[0]
    for _ in range(n_iterations):
        weight = 1.0 / np.maximum(np.abs(design @ solution - y), floor)
        solution = np.linalg.solve(
            design.T @ (design * weight[:, None]) + ridge, design.T @ (weight * y)
        )
    return float(solution[0]), float(solution[1])


class LatentIRLSCalibration(MultiHeadCalibration):
    """
    Calibrate a low-rank multitask model by fitting a readout for the new setup.

    The fit has two stages, both under an absolute-error loss solved by iteratively
    reweighted least squares, so that a misidentified reference peptide does not pull it:

    1. The pretrained setup that correlates best with the reference is mapped onto the
       observed retention times with a straight line.
    2. What that line leaves unexplained is regressed on the standardised projection, with a
       ridge penalty chosen by generalised cross-validation, so the result stays close to the
       pretrained setup unless the reference supports moving away from it.

    With fewer than ``min_distinct`` distinct reference peptidoforms only the first stage is
    used, and predictions are floored at zero when no reference retention time is negative.

    The source must be the :class:`~deeplc._factored.FactoredPredictionMatrix` that
    ``predict(..., return_matrix=True)`` returns for a multitask model, or a
    :class:`~deeplc.core.HeadColumnSource`.

    Parameters
    ----------
    min_distinct
        Fewest distinct reference peptidoforms for which the second stage is fitted.
    n_spread_heads
        How many of the best-correlating setups :meth:`disagreement` compares.

    """

    #: Tells callers that build their own source to hand over the factors, not a dense matrix.
    needs_factors = True

    def __init__(self, min_distinct: int = 15, n_spread_heads: int = 20) -> None:
        """Initialize LatentIRLSCalibration."""
        super().__init__()
        if min_distinct < 3:
            raise ValueError(f"min_distinct must be at least 3, got {min_distinct}")
        if n_spread_heads < 2:
            raise ValueError(f"n_spread_heads must be at least 2, got {n_spread_heads}")
        self.min_distinct = int(min_distinct)
        self.n_spread_heads = int(n_spread_heads)
        self._weights: np.ndarray | None = None
        self._offset = 0.0
        self._floor = -np.inf
        self._head_idx: np.ndarray | None = None
        #: Best-correlating setups and the (slope, intercept) of each one's own line.
        self._spread_heads: np.ndarray | None = None
        self._spread_lines: np.ndarray | None = None
        #: Distinct reference peptidoforms seen by the last fit.
        self.n_distinct: int | None = None

    @property
    def is_fitted(self) -> bool:
        """True once the readout has been fitted."""
        return self._weights is not None

    def fit(self, target: np.ndarray, source) -> None:
        """
        Fit the readout for the reference setup.

        Parameters
        ----------
        target
            Observed retention times of the reference, shape ``(n,)``.
        source
            Factored reference predictions, ``n`` rows.

        """
        factors = _factors(source)
        target = np.asarray(target, dtype=np.float64).ravel()
        if factors.shape[0] != target.shape[0]:
            raise CalibrationError(
                f"source has {factors.shape[0]} rows and target {target.shape[0]}"
            )
        latent = np.asarray(factors.projections, dtype=np.float64)
        finite = np.isfinite(target) & np.isfinite(latent).all(axis=1)
        if int(finite.sum()) < 3:
            raise CalibrationError("Fewer than three reference points with finite values.")
        if not finite.all():
            factors, latent, target = factors[finite], latent[finite], target[finite]

        order = _rank_heads_by_correlation(factors, target)
        best = int(order[0])
        self.selected_model_head = best
        self._head_idx = order[:1]
        self.n_distinct = _count_distinct_rows(factors, order)
        if self.n_distinct < 3:
            raise CalibrationError(
                f"The reference holds {self.n_distinct} distinct peptidoform(s); at least three "
                "are needed to calibrate. Use more confidently identified peptides as reference."
            )

        # Each of the best setups gets its own line; their spread is the per-peptide score.
        spread = order[: min(self.n_spread_heads, len(order))]
        columns = np.asarray(factors[:, spread], dtype=np.float64)
        self._spread_heads = spread
        self._spread_lines = np.array(
            [_l1_line(columns[:, i], target) for i in range(len(spread))]
        )

        # The best setup's column is (latent . direction) + shift, so its line folds into a
        # weight vector over the latent space and an offset.
        embedding = np.asarray(factors.embedding[best], dtype=np.float64)
        slope, intercept = self._spread_lines[0]
        head_scale, head_shift = float(factors.scale[best]), float(factors.shift[best])
        weights = slope * head_scale * embedding
        offset = intercept + slope * head_shift
        residual = target - (latent @ weights + offset)

        if self.n_distinct < self.min_distinct:
            self._weights, self._offset = weights, float(offset)
            self._floor = 0.0 if np.all(target >= 0.0) else -np.inf
            LOGGER.warning(
                "The calibration reference holds %d distinct peptidoforms, fewer than the %d "
                "needed to fit a readout; using a straight line on head %d.",
                self.n_distinct,
                self.min_distinct,
                best,
            )
            return

        n_rows, rank = latent.shape
        mean, spread_sd = latent.mean(axis=0), latent.std(axis=0) + 1e-6
        standardised = (latent - mean) / spread_sd
        design = np.column_stack([standardised, np.ones(n_rows)])
        # The penalty is chosen on residuals with the largest twentieth clipped, so that a few
        # misidentified peptides do not decide how far the readout may move.
        clip = np.quantile(np.abs(residual), 0.95)
        gcv = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(
            standardised, np.clip(residual, -clip, clip)
        )
        solution = np.append(gcv.coef_, gcv.intercept_)
        typical = max(1e-3, float(np.median(np.abs(residual))))
        penalty = float(gcv.alpha_) / (2 * typical)
        if self.n_distinct < 3 * rank:
            penalty = max(penalty, 20 * rank / (self.n_distinct * typical))
        ridge = np.diag(np.append(np.full(rank, penalty), 0.0))
        floor = max(1e-3, 0.01 * typical)
        for _ in range(20):
            weight = 1.0 / np.maximum(np.abs(design @ solution - residual), floor)
            solution = np.linalg.solve(
                design.T @ (design * weight[:, None]) + ridge, design.T @ (weight * residual)
            )
        correction = solution[:rank] / spread_sd
        self._weights = weights + correction
        self._offset = float(offset + solution[rank] - mean @ correction)
        self._floor = -np.inf
        LOGGER.info(
            "Fitted a readout on %d distinct peptidoforms, anchored on head %d.",
            self.n_distinct,
            best,
        )

    def transform(self, source) -> np.ndarray:
        """
        Calibrate predictions of the model this calibration was fitted with.

        Parameters
        ----------
        source
            Factored predictions, as returned by ``predict(..., return_matrix=True)``.

        """
        if self._weights is None:
            raise CalibrationError("The model has not been fitted yet. Call fit() first.")
        factors = _factors(source)
        if factors.rank != len(self._weights):
            raise CalibrationError(
                f"source has rank {factors.rank}, but the calibration was fitted at rank "
                f"{len(self._weights)}."
            )
        if factors.shape[0] == 0:
            return np.array([])
        latent = np.asarray(factors.projections, dtype=np.float64)
        return np.maximum(latent @ self._weights + self._offset, self._floor)

    def disagreement(self, source) -> np.ndarray | None:
        """
        Report how far the best-correlating setups lie apart for each input, in reference units.

        Each of those setups is mapped onto the reference with its own line, so the standard
        deviation of their estimates varies from peptide to peptide.
        """
        if self._spread_heads is None or self._spread_lines is None:
            return None
        factors = _factors(source)
        if factors.shape[0] == 0 or len(self._spread_heads) < 2:
            return None
        columns = np.asarray(factors[:, self._spread_heads], dtype=np.float64)
        estimates = columns * self._spread_lines[:, 0] + self._spread_lines[:, 1]
        return estimates.std(axis=1)
