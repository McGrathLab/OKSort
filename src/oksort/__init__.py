"""OKSort: Keypoint-based multi-object tracking using OKS similarity."""

from importlib.metadata import PackageNotFoundError, version

from .cost import (
    combined_cost_matrix,
    gate_cost_matrix,
    ocm_cost_matrix,
    oks_cost_matrix,
)
from .kalman import KeypointKalmanFilter
from .tracker import KeypointTracker
from .types import DEFAULT_SIGMA_VALUE, Detection, Track, TrackState, validate_sigmas

__all__: list[str] = [
    "DEFAULT_SIGMA_VALUE",
    "Detection",
    "KeypointKalmanFilter",
    "KeypointTracker",
    "Track",
    "TrackState",
    "combined_cost_matrix",
    "gate_cost_matrix",
    "ocm_cost_matrix",
    "oks_cost_matrix",
    "validate_sigmas",
]

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
