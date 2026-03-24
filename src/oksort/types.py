"""Core types for OKSort keypoint-based multi-object tracking."""

from dataclasses import dataclass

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

    Raises:
        ValueError: If array shapes are invalid or scale is non-positive.
    """

    keypoints: np.ndarray
    keypoint_conf: np.ndarray
    scale: float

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
