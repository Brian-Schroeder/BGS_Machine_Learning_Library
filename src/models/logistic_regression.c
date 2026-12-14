#include <math.h>
#include <stddef.h>
#include "../../include/utils.h"
#include "../../include/models/logistic_regression.h"
#include "linear_model.h"

/**
 * This function trains the logistic regression model using input features and
 * labels. It updates the model's weights by applying gradient descent.
 *
 * Parameters:
 * - X: feature matrix in row-major order (m samples x n features). Normalize it
 *   first with column_stats() and normalize_columns().
 * - y: labels, 0 or 1 (length m)
 * - m: number of samples
 * - n: number of features
 * - alpha: learning rate, e.g. 0.1 for normalized features
 * - iterations: number of steps to take, e.g. 1000
 * - weights: output array of length n + 1 for the final trained weights.
 *   weights[0] is the intercept.
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if a label isn't 0 or 1, if memory runs out, or if
 *   the weights diverge.
 *
 * Complexity:
 * - Time: O(iterations * m * n).
 */
int train_logistic_regression(const float* X, const float* y, int m, int n, float alpha, int iterations, float* weights) {
    if (y == NULL) {
        return -1;
    }
    for (int i = 0; i < m; i++) {
        if (y[i] != 0.0f && y[i] != 1.0f) {
            return -1;
        }
    }
    return train_linear_model(X, y, m, n, alpha, iterations, sigmoid, weights);
}

/**
 * Predict class labels or probabilities using trained logistic regression.
 *
 * Parameters:
 * - weights: trained model parameters (length n + 1)
 * - X_test: feature matrix for prediction (m_test x n)
 * - m_test: number of test samples
 * - n: number of features
 * - return_prob: if non-zero, return probabilities instead of class labels
 * - predictions: output array of length m_test. Probabilities are the chance
 *   of class 1. Labels are 1 where that chance is at least 0.5, else 0. A
 *   sample with a NAN feature gets NAN, because it can't be classified.
 *
 * Returns:
 * - 0 on success, -1 on invalid arguments.
 */
int predict_logistic_regression(const float* weights, const float* X_test, int m_test, int n, int return_prob, float* predictions) {
    if (predict_linear_model(weights, X_test, m_test, n, sigmoid, predictions) != 0) {
        return -1;
    }

    if (!return_prob) {
        for (int i = 0; i < m_test; i++) {
            if (!isnan(predictions[i])) {
                predictions[i] = predictions[i] >= 0.5f ? 1.0f : 0.0f;
            }
        }
    }
    return 0;
}
