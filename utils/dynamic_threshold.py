import numpy as np

def dynamic_threshold_from_negatives(
    negative_scores,
    percentile: float = 95.0,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
):
    """
    Estimate an adaptive threshold from negative-class scores.

    Args:
        negative_scores: iterable (list/ndarray/tensor) of negative confidence scores.
        percentile: percentile used to compute the threshold (default 95.0).
        min_threshold: lower bound for the threshold after clipping.
        max_threshold: upper bound for the threshold after clipping.

    Returns:
        float: threshold value in [min_threshold, max_threshold].
    """
    # Convert to a NumPy array for percentile computation
    if isinstance(negative_scores, (list, tuple)):
        arr = np.array(negative_scores)
    else:
        arr = np.asarray(negative_scores)

    if arr.size == 0:
        return 0.5

    thr = np.percentile(arr, percentile)
    thr = float(np.clip(thr, min_threshold, max_threshold))
    return thr
