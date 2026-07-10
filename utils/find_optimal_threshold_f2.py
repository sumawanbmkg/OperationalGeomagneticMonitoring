import numpy as np
from sklearn.metrics import precision_recall_curve

def find_optimal_threshold_f2(y_true, y_probs):
    """Return the threshold that maximizes the F2 score.
    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground‑truth binary labels (0/1).
    y_probs : array-like of shape (n_samples,)
        Predicted probabilities for the positive class.
    Returns
    -------
    threshold : float
        Probability threshold yielding the highest F2.
    best_f2 : float
        Corresponding F2 score.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    # avoid division by zero
    f2_scores = np.where(
        (precisions + recalls) > 0,
        (5 * precisions * recalls) / (4 * precisions + recalls),
        0.0,
    )
    # thresholds array is one element shorter than precisions/recalls, pad with max prob
    if len(thresholds) == 0:
        return 0.5, 0.0
    best_idx = np.argmax(f2_scores)
    best_thresh = thresholds[best_idx]
    best_f2 = f2_scores[best_idx]
    return best_thresh, best_f2
