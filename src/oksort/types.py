"""Core types for OKSort keypoint-based multi-object tracking."""

from dataclasses import dataclass
from enum import Enum

import numpy as np

DEFAULT_SIGMA_VALUE: float = 0.05
"""Default per-keypoint sigma value used when sigmas are not provided."""


@dataclass(frozen=True, eq=False)
class Detection:
    """A single detection with keypoints, confidences, and scale.

    Args:
        keypoints: Keypoint coordinates of shape (K, 2) where K is the number
            of keypoints. Each row is an (x, y) coordinate pair.
        keypoint_conf: Per-keypoint confidence scores of shape (K,).
            Values should be in [0, 1].
        scale: Object scale (e.g., sqrt of bounding box area). Must be
            positive.
        det_confidence: Overall detection confidence score. Used by the
            tracker for high/low confidence splitting in two-phase matching.
            When None, the tracker falls back to the mean of keypoint_conf.

    Raises:
        ValueError: If array shapes are invalid or scale is non-positive.
    """

    keypoints: np.ndarray
    keypoint_conf: np.ndarray
    scale: float
    det_confidence: float | None = None

    def __post_init__(self) -> None:
        """Validate input shapes and values."""
        if self.keypoints.ndim != 2:
            raise ValueError(f"keypoints must be 2D array, got {self.keypoints.ndim}D")
        if self.keypoints.shape[1] != 2:
            raise ValueError(
                f"keypoints must have shape (K, 2), got shape {self.keypoints.shape}"
            )
        if self.keypoints.shape[0] == 0:
            raise ValueError("keypoints must have at least 1 keypoint")
        if self.keypoint_conf.ndim != 1:
            raise ValueError(
                f"keypoint_conf must be 1D array, got {self.keypoint_conf.ndim}D"
            )
        if self.keypoint_conf.shape[0] != self.keypoints.shape[0]:
            raise ValueError(
                f"keypoint_conf length ({self.keypoint_conf.shape[0]}) must match "
                f"number of keypoints ({self.keypoints.shape[0]})"
            )
        if self.scale <= 0:
            raise ValueError(f"scale must be positive, got {self.scale}")


def validate_sigmas(sigmas: np.ndarray | None, n_keypoints: int) -> np.ndarray:
    """Validate and return per-keypoint sigma values.

    Args:
        sigmas: Per-keypoint sigma array of shape (K,), or None for defaults.
            All values must be positive (> 0).
        n_keypoints: Expected number of keypoints (K).

    Returns:
        Validated sigma array of shape (K,). If sigmas is None, returns
        uniform array filled with DEFAULT_SIGMA_VALUE.

    Raises:
        ValueError: If sigmas has wrong length, contains non-positive values,
            or is not 1D.
    """
    if sigmas is None:
        return np.full(n_keypoints, DEFAULT_SIGMA_VALUE)

    if sigmas.ndim != 1:
        raise ValueError(f"sigmas must be 1D array, got {sigmas.ndim}D")
    if sigmas.shape[0] != n_keypoints:
        raise ValueError(
            f"sigmas length ({sigmas.shape[0]}) must match n_keypoints ({n_keypoints})"
        )
    if np.any(sigmas <= 0):
        raise ValueError("All sigma values must be positive (> 0)")

    return sigmas


class TrackState(Enum):
    """Track lifecycle state.

    Attributes:
        TENTATIVE: Newly created track, not yet confirmed.
        CONFIRMED: Track confirmed after ``n_init`` consecutive detections.
        LOST: Confirmed track that is currently coasting (no recent match).
        MERGER: Track in merger state near another matched track.
    """

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    MERGER = "merger"


@dataclass(frozen=True, eq=False)
class Track:
    """Immutable snapshot of a track's state at a single frame.

    Returned by ``KeypointTracker.update()`` for each active track.

    Args:
        track_id: Unique integer track identifier (monotonically incrementing).
            Must be >= 0.
        keypoints: Estimated keypoint positions of shape (K, 2).
        keypoint_conf: Per-keypoint confidence scores of shape (K,).
            Zeros for coasting frames.
        state: Current track lifecycle state.
        det_confidence: Detection confidence from last matched detection,
            or None if the track is coasting.
        scale: Object scale from last matched detection.
        velocities: Estimated per-keypoint velocities of shape (K, 2).
        age: Frames since last detection match (0 = just matched).
        hit_streak: Consecutive frames with detection match.
        detected_count: Total number of frames with detection match.

    Raises:
        ValueError: If array shapes are inconsistent or numeric fields
            are out of range.
    """

    track_id: int
    keypoints: np.ndarray
    keypoint_conf: np.ndarray
    state: TrackState
    det_confidence: float | None
    scale: float
    velocities: np.ndarray
    age: int
    hit_streak: int
    detected_count: int

    def __post_init__(self) -> None:
        """Validate input shapes and values."""
        if self.track_id < 0:
            raise ValueError(f"track_id must be >= 0, got {self.track_id}")
        if self.keypoints.ndim != 2:
            raise ValueError(f"keypoints must be 2D array, got {self.keypoints.ndim}D")
        if self.keypoints.shape[1] != 2:
            raise ValueError(
                f"keypoints must have shape (K, 2), got shape {self.keypoints.shape}"
            )
        k = self.keypoints.shape[0]
        if self.keypoint_conf.ndim != 1:
            raise ValueError(
                f"keypoint_conf must be 1D array, got {self.keypoint_conf.ndim}D"
            )
        if self.keypoint_conf.shape[0] != k:
            raise ValueError(
                f"keypoint_conf length ({self.keypoint_conf.shape[0]}) must match "
                f"number of keypoints ({k})"
            )
        if self.velocities.ndim != 2:
            raise ValueError(
                f"velocities must be 2D array, got {self.velocities.ndim}D"
            )
        if self.velocities.shape != (k, 2):
            raise ValueError(
                f"velocities must have shape ({k}, 2), got {self.velocities.shape}"
            )
        if self.scale <= 0:
            raise ValueError(f"scale must be positive, got {self.scale}")
        if self.age < 0:
            raise ValueError(f"age must be >= 0, got {self.age}")
        if self.hit_streak < 0:
            raise ValueError(f"hit_streak must be >= 0, got {self.hit_streak}")
        if self.detected_count < 0:
            raise ValueError(f"detected_count must be >= 0, got {self.detected_count}")
