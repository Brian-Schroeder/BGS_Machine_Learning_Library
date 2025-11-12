/**
 * Compute accuracy: fraction of correct predictions.
 *
 * Parameters:
 * - y_true: ground-truth labels (length `size`)
 * - y_pred: predicted labels (length `size`)
 * - size: number of samples
 *
 * Returns:
 * - accuracy as a float between 0 and 1.
 */
accuracy_score(float* y_true, float* y_pred, int size) {
    
}

/**
 * Compute precision for binary classification: TP / (TP + FP).
 *
 * Parameters:
 * - y_true: ground-truth labels (0/1)
 * - y_pred: predicted labels (0/1)
 * - size: number of samples
 *
 * Returns:
 * - precision as a float between 0 and 1. Caller should handle division-by-zero.
 */
precision_score() {

}

/**
 * Compute recall (sensitivity) for binary classification: TP / (TP + FN).
 *
 * Parameters:
 * - y_true: ground-truth labels (0/1)
 * - y_pred: predicted labels (0/1)
 * - size: number of samples
 *
 * Returns:
 * - recall as a float between 0 and 1.
 */
recall_score() {

}

/**
 * Compute F1 score: harmonic mean of precision and recall.
 *
 * Parameters:
 * - y_true: ground-truth labels (0/1)
 * - y_pred: predicted labels (0/1)
 * - size: number of samples
 *
 * Returns:
 * - F1 score as a float between 0 and 1.
 */
f1_score() {

}

/**
 * Build a confusion matrix for binary classification: [[TN, FP],[FN, TP]].
 *
 * Parameters:
 * - y_true: ground-truth labels (0/1)
 * - y_pred: predicted labels (0/1)
 * - size: number of samples
 * - out_matrix: pointer to an int[2][2] or equivalent storage where the
 *   counts will be written
 *
 * Returns:
 * - status code (0 success).
 */
confusion_matrix() {

}