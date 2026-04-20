"""Cost functions for keypoint-based multi-object tracking association."""

import numpy as np


def oks_cost_matrix(
    pred_kps: np.ndarray,
    det_kps: np.ndarray,
    det_conf: np.ndarray,
    scales: np.ndarray,
    sigmas: np.ndarray,
) -> np.ndarray:
    """Compute OKS (Object Keypoint Similarity) cost matrix.

    OKS measures similarity between predicted track keypoints and detected
    keypoints, weighted by per-keypoint confidence and normalized by object
    scale and per-keypoint sigma values.

    Formula per keypoint k:
        oks_k = exp(-d_k^2 / (2 * s^2 * sigma_k^2))
    Final OKS = weighted mean over keypoints using detection confidence.

    Args:
        pred_kps: Predicted keypoints for N tracks, shape (N, K, 2).
        det_kps: Detected keypoints for M detections, shape (M, K, 2).
        det_conf: Per-keypoint detection confidence, shape (M, K).
        scales: Object scales for each detection, shape (M,).
        sigmas: Per-keypoint sigma weights, shape (K,).

    Returns:
        OKS similarity matrix of shape (N, M) with values in [0, 1].
        Higher values indicate greater similarity.
    """
    n_tracks = pred_kps.shape[0]
    n_dets = det_kps.shape[0]

    # Handle empty inputs
    if n_tracks == 0 or n_dets == 0:
        return np.empty((n_tracks, n_dets))

    # Squared Euclidean distances per keypoint: (N, M, K)
    diff = pred_kps[:, np.newaxis, :, :] - det_kps[np.newaxis, :, :, :]
    d_sq = np.sum(diff**2, axis=-1)  # (N, M, K)

    # Clamp scales to floor of 1.0 to avoid degenerate OKS for tiny objects
    clamped_scales = np.maximum(scales, 1.0)

    # Denominator: 2 * scale^2 * sigma^2, broadcast to (M, K)
    denom = 2.0 * (clamped_scales[:, np.newaxis] ** 2) * (sigmas[np.newaxis, :] ** 2)

    # Per-keypoint OKS: (N, M, K)
    oks_per_kp = np.exp(-d_sq / denom[np.newaxis, :, :])

    # Weighted mean over keypoints using detection confidence
    weighted = oks_per_kp * det_conf[np.newaxis, :, :]  # (N, M, K)
    conf_sum = np.sum(det_conf, axis=-1)  # (M,)
    oks = np.sum(weighted, axis=-1) / np.maximum(conf_sum[np.newaxis, :], 1e-8)

    return oks


def ocm_cost_matrix(
    pred_kps: np.ndarray,
    det_kps: np.ndarray,
    heading_indices: tuple[int, int],
) -> np.ndarray:
    """Compute OCM (Orientation Consistency Measure) cost matrix.

    OCM measures similarity between heading vectors derived from specified
    keypoint pairs. Uses cosine similarity clamped to [0, 1] (anti-parallel
    directions treated as dissimilar).

    Args:
        pred_kps: Predicted keypoints for N tracks, shape (N, K, 2).
        det_kps: Detected keypoints for M detections, shape (M, K, 2).
        heading_indices: Tuple (idx_from, idx_to) specifying which keypoint
            pair defines the heading vector.

    Returns:
        OCM similarity matrix of shape (N, M) with values in [0, 1].
        1.0 = parallel headings, 0.0 = perpendicular or anti-parallel.
        Zero-length heading vectors produce 0.0 for that pair.
    """
    n_tracks = pred_kps.shape[0]
    n_dets = det_kps.shape[0]

    # Handle empty inputs
    if n_tracks == 0 or n_dets == 0:
        return np.empty((n_tracks, n_dets))

    idx_from, idx_to = heading_indices

    # Heading vectors: (N, 2) and (M, 2)
    pred_heading = pred_kps[:, idx_to, :] - pred_kps[:, idx_from, :]
    det_heading = det_kps[:, idx_to, :] - det_kps[:, idx_from, :]

    # Norms
    pred_norm = np.linalg.norm(pred_heading, axis=-1, keepdims=True)  # (N, 1)
    det_norm = np.linalg.norm(det_heading, axis=-1, keepdims=True)  # (M, 1)

    # Normalize; degenerate (zero-length) vectors get default [1, 0]
    # (matching source: collapsed keypoints treated as parallel = similar)
    eps = 1e-9
    default_heading = np.array([1.0, 0.0])
    pred_is_zero = pred_norm.squeeze(-1) <= eps  # (N,)
    det_is_zero = det_norm.squeeze(-1) <= eps  # (M,)

    safe_pred_norm = np.maximum(pred_norm, eps)
    safe_det_norm = np.maximum(det_norm, eps)
    pred_unit = pred_heading / safe_pred_norm
    det_unit = det_heading / safe_det_norm
    pred_unit[pred_is_zero] = default_heading
    det_unit[det_is_zero] = default_heading

    # Cosine similarity: (N, M) via dot product
    cos_sim = pred_unit @ det_unit.T  # (N, M)

    # Clamp to [0, 1]: anti-parallel treated as dissimilar
    ocm = np.clip(cos_sim, 0.0, 1.0)

    return ocm


def combined_cost_matrix(
    pred_kps: np.ndarray,
    det_kps: np.ndarray,
    det_conf: np.ndarray,
    scales: np.ndarray,
    sigmas: np.ndarray,
    heading_indices: tuple[int, int] | None = None,
    lambda_ocm: float = 0.5,
) -> np.ndarray:
    """Compute combined cost matrix from OKS and OCM similarities.

    Cost = (1 - OKS) + lambda_ocm * (1 - OCM)

    When heading_indices is None, OCM is skipped and cost = (1 - OKS).

    Args:
        pred_kps: Predicted keypoints for N tracks, shape (N, K, 2).
        det_kps: Detected keypoints for M detections, shape (M, K, 2).
        det_conf: Per-keypoint detection confidence, shape (M, K).
        scales: Object scales for each detection, shape (M,).
        sigmas: Per-keypoint sigma weights, shape (K,).
        heading_indices: Optional tuple (idx_from, idx_to) for OCM heading
            vector. If None, OCM is omitted.
        lambda_ocm: Weight for OCM term. Defaults to 0.5.

    Returns:
        Cost matrix of shape (N, M). Lower values indicate better matches.
    """
    oks = oks_cost_matrix(pred_kps, det_kps, det_conf, scales, sigmas)
    cost = 1.0 - oks

    if heading_indices is not None:
        ocm = ocm_cost_matrix(pred_kps, det_kps, heading_indices)
        cost = cost + lambda_ocm * (1.0 - ocm)

    return cost


def gate_cost_matrix(
    cost: np.ndarray,
    distances: np.ndarray,
    distance_threshold: float,
    cost_threshold: float,
) -> np.ndarray:
    """Apply distance and cost gating to a cost matrix.

    Sets cost entries to infinity where pairs exceed either the distance
    threshold or the cost threshold. Both thresholds are applied
    independently against the original (ungated) values.

    Args:
        cost: Cost matrix of shape (N, M).
        distances: Centroid distance matrix of shape (N, M).
        distance_threshold: Maximum allowed centroid distance. Pairs with
            distance > threshold are gated (set to inf).
        cost_threshold: Maximum allowed cost value. Pairs with original
            cost > threshold are gated (set to inf).

    Returns:
        Gated cost matrix of shape (N, M) with inf for gated entries.
    """
    gated = cost.copy()
    gated[distances > distance_threshold] = np.inf
    gated[cost > cost_threshold] = np.inf
    return gated
