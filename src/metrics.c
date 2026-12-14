#include <math.h>
#include <stddef.h>
#include "../include/metrics.h"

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
 * - NAN if a pointer is NULL or size <= 0.
 */
float accuracy_score(const float* y_true, const float* y_pred, int size) {
    if (y_true == NULL || y_pred == NULL || size <= 0) {
        return NAN;
    }

    int correct = 0;
    for (int i = 0; i < size; i++) {
        if (y_true[i] == y_pred[i]) {
            correct++;
        }
    }
    return (float)correct / size;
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
 * - precision as a float between 0 and 1.
 * - 0 if nothing was predicted positive, where the formula divides by zero.
 * - NAN if a pointer is NULL or size <= 0.
 */
float precision_score(const float* y_true, const float* y_pred, int size) {
    int matrix[2][2];
    if (confusion_matrix(y_true, y_pred, size, matrix) != 0) {
        return NAN;
    }

    int truePositives = matrix[1][1];
    int predictedPositives = matrix[1][1] + matrix[0][1];
    return predictedPositives > 0 ? (float)truePositives / predictedPositives : 0.0f;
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
 * - 0 if there are no positive samples, where the formula divides by zero.
 * - NAN if a pointer is NULL or size <= 0.
 */
float recall_score(const float* y_true, const float* y_pred, int size) {
    int matrix[2][2];
    if (confusion_matrix(y_true, y_pred, size, matrix) != 0) {
        return NAN;
    }

    int truePositives = matrix[1][1];
    int actualPositives = matrix[1][1] + matrix[1][0];
    return actualPositives > 0 ? (float)truePositives / actualPositives : 0.0f;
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
 * - 0 if precision and recall are both 0.
 * - NAN if a pointer is NULL or size <= 0.
 */
float f1_score(const float* y_true, const float* y_pred, int size) {
    float precision = precision_score(y_true, y_pred, size);
    float recall = recall_score(y_true, y_pred, size);
    if (precision + recall == 0.0f) {
        return 0.0f;
    }
    return 2.0f * precision * recall / (precision + recall);
}

/**
 * Build a confusion matrix for binary classification: [[TN, FP],[FN, TP]].
 *
 * Parameters:
 * - y_true: ground-truth labels (0/1)
 * - y_pred: predicted labels (0/1)
 * - size: number of samples
 * - matrix: int[2][2] where the counts will be written. The row is the true
 *   label and the column is the predicted label.
 *
 * Returns:
 * - status code (0 success, -1 if a pointer is NULL or size <= 0).
 *
 * Notes:
 * - A label of exactly 1 counts as positive and anything else as negative.
 */
int confusion_matrix(const float* y_true, const float* y_pred, int size, int matrix[2][2]) {
    if (y_true == NULL || y_pred == NULL || matrix == NULL || size <= 0) {
        return -1;
    }

    matrix[0][0] = matrix[0][1] = matrix[1][0] = matrix[1][1] = 0;
    for (int i = 0; i < size; i++) {
        int actual = y_true[i] == 1.0f;
        int predicted = y_pred[i] == 1.0f;
        matrix[actual][predicted]++;
    }
    return 0;
}
