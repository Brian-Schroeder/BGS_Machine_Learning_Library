#include <math.h>
#include <stdlib.h>
#include "../../include/utils.h"
#include "../../include/models/svm.h"
#include "linear_model.h"
#include "model_utils.h"

/**
 * Training stops early once no sample is further than this from its best value.
 */
#define TOLERANCE 1e-4

/**
 * Train a linear support vector machine.
 *
 * Finds the weights that minimize
 *   ||weights||^2 / 2 + C * sum(max(0, 1 - label * score))
 * where label is -1 or +1. The second part is the hinge loss.
 *
 * It uses dual coordinate descent. Every sample has an importance between 0 and
 * C, and the weights are the sum of importance * label * sample. Each step
 * sets one importance to its best value while the others stay fixed. Samples
 * that end up with an importance above 0 are the support vectors.
 *
 * Parameters:
 * - X: feature matrix in row-major order (m x n). Normalize it first with
 *   column_stats() and normalize_columns().
 * - y: labels, 0 or 1 (length m)
 * - m: number of samples
 * - n: number of features
 * - C: how strongly to penalize samples on the wrong side, e.g. 1
 * - iterations: most passes to make over the samples, e.g. 1000
 * - weights: output array of length n + 1. weights[0] is the intercept.
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if a label isn't 0 or 1, if X contains NAN or
 *   infinity, or if memory runs out.
 *
 * Complexity:
 * - Time: O(iterations * m * n), often less because it stops early.
 */
int train_svm(const float* X, const float* y, int m, int n, float C, int iterations, float* weights) {
    if (X == NULL || y == NULL || weights == NULL || m <= 0 || n <= 0) {
        return -1;
    }
    if (!(C > 0.0f) || !isfinite(C) || iterations < 0) {
        return -1;
    }
    if (!all_finite(X, (size_t)m * n) || !valid_labels(y, m, 2)) {
        return -1;
    }

    double* w = calloc((size_t)n + 1, sizeof(double));
    double* importance = calloc(m, sizeof(double));
    double* squaredLength = malloc((size_t)m * sizeof(double));
    int* order = malloc((size_t)m * sizeof(int));
    if (w == NULL || importance == NULL || squaredLength == NULL || order == NULL) {
        free(w);
        free(importance);
        free(squaredLength);
        free(order);
        return -1;
    }

    for (int i = 0; i < m; i++) {
        order[i] = i;
        squaredLength[i] = 1.0; /* the intercept acts as a feature that is always 1 */
        for (int j = 0; j < n; j++) {
            double x = X[(size_t)i * n + j];
            squaredLength[i] += x * x;
        }
    }

    for (int iteration = 0; iteration < iterations; iteration++) {
        double furthest = 0.0;

        for (int s = 0; s < m; s++) {
            /* a new random order on every pass converges faster */
            int swap = s + random_int(m - s);
            int i = order[swap];
            order[swap] = order[s];
            order[s] = i;

            const float* row = X + (size_t)i * n;
            double label = y[i] == 1.0f ? 1.0 : -1.0;
            double score = w[0];
            for (int j = 0; j < n; j++) {
                score += w[j + 1] * row[j];
            }

            /* skip if the best value is past the limit it is already at */
            double gradient = label * score - 1.0;
            if ((importance[i] == 0.0 && gradient >= 0.0) || (importance[i] == C && gradient <= 0.0)) {
                continue;
            }
            furthest = fmax(furthest, fabs(gradient));

            double updated = importance[i] - gradient / squaredLength[i];
            updated = fmin(fmax(updated, 0.0), C);
            double change = (updated - importance[i]) * label;
            importance[i] = updated;
            w[0] += change;
            for (int j = 0; j < n; j++) {
                w[j + 1] += change * row[j];
            }
        }

        if (furthest < TOLERANCE) {
            break;
        }
    }

    for (int j = 0; j <= n; j++) {
        weights[j] = (float)w[j];
    }

    free(w);
    free(importance);
    free(squaredLength);
    free(order);
    return 0;
}

/**
 * Predict using a trained linear support vector machine.
 *
 * Parameters:
 * - weights: model parameters from training (length n + 1)
 * - X_test: feature matrix for prediction (m_test x n)
 * - m_test: number of test samples
 * - n: number of features
 * - return_score: if non-zero, return raw scores instead of class labels. A
 *   score above 0 means class 1, and one past -1 or +1 is outside the margin.
 * - predictions: output array of length m_test
 *
 * Returns:
 * - 0 on success, -1 on invalid arguments or if X_test contains NAN or infinity.
 */
int predict_svm(const float* weights, const float* X_test, int m_test, int n, int return_score, float* predictions) {
    if (X_test == NULL || m_test <= 0 || n <= 0 || !all_finite(X_test, (size_t)m_test * n)) {
        return -1;
    }
    if (predict_linear_model(weights, X_test, m_test, n, NULL, predictions) != 0) {
        return -1;
    }

    if (!return_score) {
        for (int i = 0; i < m_test; i++) {
            predictions[i] = predictions[i] > 0.0f ? 1.0f : 0.0f;
        }
    }
    return 0;
}
