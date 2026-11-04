"""NumPy-only feature-age evaluation for M3ED static-scene tracks."""

import numpy as np


def feature_age_metrics(trajectory, visible, predictions, timestamps_us,
                        error_threshold_px=5.0, efa_thresholds_px=None):
    """Relative feature age on each point's initial uninterrupted visible span.

    FA averages positive relative age over the configured thresholds (1..31px).
    EFA averages age over *all* eligible tracks at the same thresholds.
    The selected threshold (default 5px) is also reported separately.
    First error > threshold permanently ends the predicted lifetime at the
    last correct timestamp. A failure at the first post-query sample is zero.
    GT invisibility ends the opportunity span; re-entry does not restart age.
    This adapts the repository's feature-tracking benchmark to occluded M3ED
    tracks, using explicit last-correct timestamps rather than array offsets.
    """
    gt, pred = np.asarray(trajectory, np.float64), np.asarray(predictions, np.float64)
    visible = np.asarray(visible, bool)
    times = np.asarray(timestamps_us)
    thresholds = np.asarray(list(range(1, 32)) if efa_thresholds_px is None else efa_thresholds_px,
                            dtype=np.float64)
    if (gt.ndim != 3 or gt.shape[-1] != 2 or pred.shape != gt.shape or visible.shape != gt.shape[:2]
            or gt.shape[0] < 2 or gt.shape[1] < 1 or times.shape != (gt.shape[0],)
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or not np.isfinite(error_threshold_px) or error_threshold_px <= 0
            or thresholds.ndim != 1 or not len(thresholds) or not np.isfinite(thresholds).all()
            or np.any(thresholds <= 0) or len(np.unique(thresholds)) != len(thresholds)):
        raise ValueError("Invalid feature-age inputs/thresholds")
    if not visible[0].all() or np.any(visible & ~np.isfinite(gt).all(axis=-1)):
        raise ValueError("Feature-age queries must be visible; visible GT must be finite")
    # Subtract integer timestamps before casting to retain microsecond accuracy.
    relative_times = (times - times[0]).astype(np.float64)
    ends = np.array([int(np.flatnonzero(~visible[:, p])[0]) - 1 if (~visible[:, p]).any()
                     else len(times) - 1 for p in range(gt.shape[1])])
    eligible = np.flatnonzero(ends >= 1)
    requested = np.r_[float(error_threshold_px), thresholds]
    ages = np.zeros((len(requested), len(eligible)), np.float64)
    seconds_at_fa = np.zeros(len(eligible), np.float64)
    for column, point in enumerate(eligible):
        end = ends[point]
        differences = pred[1:end + 1, point] - gt[1:end + 1, point]
        errors = np.linalg.norm(differences, axis=-1)
        errors[~np.isfinite(errors)] = np.inf
        for row, threshold in enumerate(requested):
            failed = np.flatnonzero(errors > threshold)
            last_correct = int(failed[0]) if len(failed) else end
            ages[row, column] = relative_times[last_correct] / relative_times[end]
            if row == 0:
                seconds_at_fa[column] = relative_times[last_correct] / 1e6
    positive = ages[0] > 0
    sweep_positive = ages[1:] > 0
    sweep_counts = sweep_positive.sum(axis=1)
    # Match the EC/EDS benchmark: first average stable-track age per
    # threshold, then average those ages across thresholds. An empty stable
    # set contributes zero at that threshold.
    sweep_fa = np.divide(ages[1:].sum(axis=1), sweep_counts,
                         out=np.zeros(len(thresholds), np.float64), where=sweep_counts > 0)
    metrics = {
        "fa": float(sweep_fa.mean()) if len(eligible) else None,
        "efa": float(ages[1:].mean()) if len(eligible) else None,
        "fa_at_fa_threshold": float(ages[0, positive].mean()) if positive.any()
                              else (0.0 if len(eligible) else None),
        "efa_at_fa_threshold": float(ages[0].mean()) if len(eligible) else None,
        "fa_inlier_ratio": float(positive.mean()) if len(eligible) else None,
        "fa_inlier_ratio_mean": float(sweep_positive.mean()) if len(eligible) else None,
        "fa_seconds": float(seconds_at_fa[positive].mean()) if positive.any() else (0.0 if len(eligible) else None),
        "feature_age_tracks": int(len(eligible)),
        "feature_age_excluded_tracks": int(gt.shape[1] - len(eligible)),
    }
    curve = []
    for row, threshold in enumerate(thresholds, 1):
        curve.append({"threshold_px": float(threshold),
                      "fa": float(sweep_fa[row - 1]) if len(eligible) else None,
                      "efa": float(ages[row].mean()) if len(eligible) else None,
                      "inlier_ratio": float(sweep_positive[row - 1].mean()) if len(eligible) else None})
    return metrics, curve
