#ifndef LINEAR_REGRESSION_H
#define LINEAR_REGRESSION_H

/**
 * X is an (m x n) row-major matrix. The weights have n + 1 elements:
 * weights[0] is the intercept and weights[j + 1] belongs to feature j.
 *
 * Every function here returns 0 on success and -1 on error.
 */

/**
 * Find the exact least squares solution. Needs no hyperparameters.
 */
int train_linear_regression(const float* X, const float* y, int m, int n, float* weights);

/**
 * Find the solution step by step with gradient descent.
 * Normalize the features first.
 */
int train_linear_regression_gd(const float* X, const float* y, int m, int n, float alpha, int iterations, float* weights);

/**
 * Write one prediction per row of X_test into predictions (length m_test).
 */
int predict_linear_regression(const float* weights, const float* X_test, int m_test, int n, float* predictions);

#endif
