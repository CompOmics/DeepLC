"""Calibration utilities."""

from deeplc.calibration.latent import LatentIRLSCalibration
from deeplc.calibration.multihead import (
    MultiHeadCalibration,
    MultiHeadPiecewiseLinearCalibration,
    MultiHeadRidgeCalibration,
    MultiHeadSplineCalibration,
    upgrade_calibration,
)
from deeplc.calibration.simple import (
    Calibration,
    IdentityCalibration,
    PiecewiseLinearCalibration,
    SplineTransformerCalibration,
)
from deeplc.exceptions import CalibrationError

__all__ = [
    "Calibration",
    "CalibrationError",
    "IdentityCalibration",
    "LatentIRLSCalibration",
    "MultiHeadCalibration",
    "MultiHeadPiecewiseLinearCalibration",
    "MultiHeadRidgeCalibration",
    "MultiHeadSplineCalibration",
    "PiecewiseLinearCalibration",
    "SplineTransformerCalibration",
    "upgrade_calibration",
]
