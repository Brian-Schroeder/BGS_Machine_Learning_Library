#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "../../include/linalg.h"
#include "../../include/stats.h"
#include "../../include/models/linear_regression.h"
#include "linear_model.h"

/**
 * Train a linear regression model using ordinary least squares.
 *
 * Solves the normal equation, weights = (X^T X)^-1 X^T y, which gives the
 * weights with the smallest possible mean squared error in one step.
 *
 * Parameters:
 * - X: feature matrix in row-major order (m x n)
 * - y: target vector (length m)
 * - m: number of samples
 * - n: number of features
 * - weights: output array of length n + 1. weights[0] is the intercept.
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments or if memory runs out.
 * - -1 if X or y contains NAN or infinity.
 * - -1 if there is no single best solution: fewer than n + 1 samples, a
 *   feature that never changes, or a feature that can be calculated exactly
 *   from the others.
 *
 * Notes:
 * - The features are normalized internally, because solving with the raw
 *   values loses too much float precision. The returned weights are for the
 *   original values, so X needs no preparation.
 *
 * Complexity:
 * - Time: O(m * n^2 + n^3).
 */
int train_linear_regression(const float* X, const float* y, int m, int n, float* weights) {
    if (X == NULL || y == NULL || weights == NULL || m <= 0 || n <= 0) {
        return -1;
    }
    if (m <= n) {
        return -1;
    }

    size_t features = (size_t)n;
    size_t samples = (size_t)m;

    float* means = malloc(features * sizeof(float));
    float* stdDevs = malloc(features * sizeof(float));
    float* scaled = malloc(samples * features * sizeof(float));
    float* scaledT = malloc(samples * features * sizeof(float));
    float* centeredY = malloc(samples * sizeof(float));
    float* XtX = malloc(features * features * sizeof(float));
    float* inverse = malloc(features * features * sizeof(float));
    float* Xty = malloc(features * sizeof(float));
    int status = -1;

    if (means == NULL || stdDevs == NULL || scaled == NULL || scaledT == NULL
        || centeredY == NULL || XtX == NULL || inverse == NULL || Xty == NULL) {
        goto cleanup;
    }

    /* with X and y both centered on 0, the intercept drops out of the problem */
    memcpy(scaled, X, samples * features * sizeof(float));
    column_stats(X, m, n, means, stdDevs);
    normalize_columns(scaled, m, n, means, stdDevs);

    float meanY = getMean(y, m);
    for (int i = 0; i < m; i++) {
        centeredY[i] = y[i] - meanY;
    }

    /* weights = (X^T X)^-1 X^T y */
    transposeMatrix(scaled, m, n, scaledT);
    matrixMultiply(scaledT, scaled, n, m, n, XtX);
    matrixMultiply(scaledT, centeredY, n, m, 1, Xty);
    if (inverse_matrix(XtX, n, inverse) != 0) {
        goto cleanup;
    }
    matrixMultiply(inverse, Xty, n, n, 1, weights + 1);

    /* convert the weights back to the original scale and find the intercept */
    double intercept = meanY;
    for (int j = 0; j < n; j++) {
        weights[j + 1] /= stdDevs[j];
        intercept -= (double)weights[j + 1] * means[j];
    }
    weights[0] = (float)intercept;

    /* a NAN or infinity anywhere in y ends up in the weights */
    status = 0;
    for (int j = 0; j <= n; j++) {
        if (!isfinite(weights[j])) {
            status = -1;
        }
    }

cleanup:
    free(means);
    free(stdDevs);
    free(scaled);
    free(scaledT);
    free(centeredY);
    free(XtX);
    free(inverse);
    free(Xty);
    return status;
}

/**
 * Train a linear regression model using gradient descent.
 *
 * Gets close to the train_linear_regression() answer in many small steps. It
 * is the better choice with a large number of features, where inverting an
 * (n x n) matrix is slow, or when features overlap.
 *
 * Parameters:
 * - X: feature matrix in row-major order (m x n). Normalize it first with
 *   column_stats() and normalize_columns().
 * - y: target vector (length m)
 * - m: number of samples
 * - n: number of features
 * - alpha: learning rate, e.g. 0.1 for normalized features
 * - iterations: number of steps to take, e.g. 1000
 * - weights: output array of length n + 1. weights[0] is the intercept.
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if memory runs out, or if alpha is so large that
 *   the weights diverge.
 *
 * Complexity:
 * - Time: O(iterations * m * n).
 */
int train_linear_regression_gd(const float* X, const float* y, int m, int n, float alpha, int iterations, float* weights) {
    return train_linear_model(X, y, m, n, alpha, iterations, NULL, weights);
}

/**
 * Predict using a trained linear regression model.
 *
 * Parameters:
 * - weights: model parameters from training (length n + 1)
 * - X_test: feature matrix for prediction (m_test x n)
 * - m_test: number of test samples
 * - n: number of features
 * - predictions: output array of length m_test
 *
 * Returns:
 * - 0 on success, -1 on invalid arguments.
 */
int predict_linear_regression(const float* weights, const float* X_test, int m_test, int n, float* predictions) {
    return predict_linear_model(weights, X_test, m_test, n, NULL, predictions);
}
