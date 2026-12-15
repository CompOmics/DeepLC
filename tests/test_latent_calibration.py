"""Fitting a new setup's readout in the low-rank space of a multitask head."""

from __future__ import annotations

import numpy as np
import pytest
from psm_utils import PSM, PSMList

from deeplc import core
from deeplc._factored import FactoredPredictionMatrix
from deeplc.calibration import LatentIRLSCalibration
from deeplc.exceptions import CalibrationError

RANK, N_HEADS = 8, 40


def _factors(n: int, seed: int = 0) -> tuple[FactoredPredictionMatrix, np.ndarray]:
    """A factored matrix and the retention times of a setup none of its heads describes."""
    rng = np.random.default_rng(seed)
    projections = rng.normal(size=(n, RANK))
    embedding = rng.normal(size=(N_HEADS, RANK))
    scale = rng.uniform(5, 15, N_HEADS)
    shift = rng.uniform(20, 60, N_HEADS)
    true_weights = 10 * embedding[3] + rng.normal(scale=2.0, size=RANK)
    target = projections @ true_weights + 40.0
    return FactoredPredictionMatrix(projections, embedding, scale, shift), target


def test_readout_beats_the_best_head_and_ignores_gross_outliers():
    factors, target = _factors(1200)
    reference, test = slice(0, 600), slice(600, 1200)
    observed = target[reference].copy()
    observed[:40] += 80.0  # misidentified peptides

    calibration = LatentIRLSCalibration()
    calibration.fit(target=observed, source=factors[np.arange(600)])
    predicted = calibration.transform(factors[np.arange(600, 1200)])

    best = calibration.selected_model_head
    slope, intercept = np.polyfit(np.asarray(factors[reference, best]), observed, 1)
    line = intercept + slope * np.asarray(factors[test, best])
    assert np.abs(predicted - target[test]).mean() < 0.2
    assert np.abs(predicted - target[test]).mean() < np.abs(line - target[test]).mean() / 5


def test_small_reference_uses_a_floored_line():
    factors, target = _factors(200)
    target = target - target.min()
    rows = np.arange(10)
    calibration = LatentIRLSCalibration()
    calibration.fit(target=target[rows], source=factors[rows])
    assert calibration.n_distinct == 10
    predicted = calibration.transform(factors)
    assert predicted.min() >= 0.0
    # a line on one head: the prediction is an affine function of that head's column
    column = np.asarray(factors[:, calibration.selected_model_head])
    keep = predicted > 0
    assert np.corrcoef(column[keep], predicted[keep])[0, 1] > 0.999999


def test_repeated_peptidoforms_count_once():
    factors, target = _factors(200)
    rows = np.repeat(np.arange(8), 5)
    calibration = LatentIRLSCalibration()
    calibration.fit(target=target[rows], source=factors[rows])
    assert calibration.n_distinct == 8


def test_disagreement_is_one_score_per_input():
    factors, target = _factors(300)
    calibration = LatentIRLSCalibration()
    assert calibration.disagreement(factors) is None
    calibration.fit(target=target, source=factors)
    spread = calibration.disagreement(factors)
    assert spread.shape == (300,)
    assert np.all(spread >= 0)


def test_dense_matrix_is_rejected():
    factors, target = _factors(100)
    with pytest.raises(CalibrationError, match="low-rank factors"):
        LatentIRLSCalibration().fit(target=target, source=np.asarray(factors))


def test_unfitted_transform_raises():
    factors, _ = _factors(10)
    with pytest.raises(CalibrationError):
        LatentIRLSCalibration().transform(factors)


def test_predict_and_calibrate_accepts_the_latent_calibration():
    peptides = [
        "AAGPSLSHTSGGTQSK", "AGFAGDDAPR", "AIQEYNQDK", "AAYFGILEK", "ADTQLDESSEQIDEEELTSK",
        "AHQVVEDGYEFFAK", "ALDQFVNFSEQK", "AAPFSPAEK", "VGAHAGEYGAEALER", "LNLSPLGEEMR",
    ]  # fmt: skip
    uncalibrated = core.predict(peptides)
    reference = PSMList(
        psm_list=[
            PSM(peptidoform=p, spectrum_id=str(i), retention_time=float(2 * rt + 5))
            for i, (p, rt) in enumerate(zip(peptides, uncalibrated, strict=True))
        ]
    )
    predicted = core.predict_and_calibrate(
        peptides, psm_list_reference=reference, calibration=LatentIRLSCalibration()
    )
    assert np.abs(predicted - (2 * uncalibrated + 5)).mean() < 2.0
