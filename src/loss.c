#include <math.h>
#include <stddef.h>
#include "../include/loss.h"

/**
 * Smallest probability passed to log(), because log(0) is -infinity.
 */
#define EPSILON 1e-7

static double clampProbability(double p) {
    if (p < EPSILON) return EPSILON;
    if (p > 1.0 - EPSILON) return 1.0 - EPSILON;
    return p;
}

/**
 * Mean Squared Error (MSE) loss.
 *
 * Parameters:
 * - y_true: ground-truth target values (length `size`)
 * - y_pred: predicted values (length `size`)
 * - size: number of elements/samples
 *
 * Returns:
 * - the computed MSE as a float (average squared difference).
 * - NAN if a pointer is NULL or size <= 0.
 */
float mean_squared_error(const float* y_true, const float* y_pred, int size) {
    if (y_true == NULL || y_pred == NULL || size <= 0) {
        return NAN;
    }

    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        double diff = (double)y_true[i] - y_pred[i];
        sum += diff * diff;
    }
    return (float)(sum / size);
}

/**
 * Cross-entropy loss for one-hot or probability predictions:
 * -sum(y_true * log(y_pred)).
 *
 * This is the loss of one sample, with one element per class. For 0/1 labels
 * with one element per sample, use binary_cross_entropy_loss().
 *
 * Parameters:
 * - y_true: ground-truth probabilities / one-hot labels (length `size`)
 * - y_pred: predicted probabilities (length `size`), expected in (0,1)
 * - size: number of elements
 *
 * Returns:
 * - cross-entropy loss as a float.
 * - NAN if a pointer is NULL or size <= 0.
 *
 * Notes:
 * - `y_pred` is clamped away from 0 and 1 to guard against log(0).
 */
float cross_entropy_loss(const float* y_true, const float* y_pred, int size) {
    if (y_true == NULL || y_pred == NULL || size <= 0) {
        return NAN;
    }

    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum -= y_true[i] * log(clampProbability(y_pred[i]));
    }
    return (float)sum;
}

/**
 * Binary cross-entropy loss, the loss that logistic regression minimizes:
 * -mean(y_true * log(y_pred) + (1 - y_true) * log(1 - y_pred)).
 *
 * Parameters:
 * - y_true: ground-truth labels (0/1) of length `size`
 * - y_pred: predicted probabilities of class 1 (length `size`)
 * - size: number of samples
 *
 * Returns:
 * - average loss per sample as a float.
 * - NAN if a pointer is NULL or size <= 0.
 *
 * Notes:
 * - `y_pred` is clamped away from 0 and 1 to guard against log(0).
 */
float binary_cross_entropy_loss(const float* y_true, const float* y_pred, int size) {
    if (y_true == NULL || y_pred == NULL || size <= 0) {
        return NAN;
    }

    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        double p = clampProbability(y_pred[i]);
        sum -= y_true[i] * log(p) + (1.0 - y_true[i]) * log(1.0 - p);
    }
    return (float)(sum / size);
}

/**
 * Hinge loss, commonly used for SVM-style classification:
 * mean(max(0, 1 - y_true * y_pred)).
 *
 * Parameters:
 * - y_true: true labels (-1 or +1) of length `size`
 * - y_pred: raw prediction scores (length `size`)
 * - size: number of samples
 *
 * Returns:
 * - hinge loss as a float (average over samples).
 * - NAN if a pointer is NULL or size <= 0.
 */
float hinge_loss(const float* y_true, const float* y_pred, int size) {
    if (y_true == NULL || y_pred == NULL || size <= 0) {
        return NAN;
    }

    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        double margin = 1.0 - (double)y_true[i] * y_pred[i];
        if (margin > 0.0) {
            sum += margin;
        }
    }
    return (float)(sum / size);
}
