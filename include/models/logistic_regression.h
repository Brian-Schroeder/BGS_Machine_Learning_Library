#ifndef LOGISTIC_REGRESSION_H
#define LOGISTIC_REGRESSION_H

/**
 * X is an (m x n) row-major matrix. The weights have n + 1 elements:
 * weights[0] is the intercept and weights[j + 1] belongs to feature j.
 *
 * Every function here returns 0 on success and -1 on error.
 */

/**
 * Train on 0/1 labels with gradient descent. Normalize the features first.
 */
int train_logistic_regression(const float* X, const float* y, int m, int n, float alpha, int iterations, float* weights);

/**
 * Write one prediction per row of X_test into predictions (length m_test):
 * the probability of class 1 if return_prob is non-zero, else a 0/1 label.
 */
int predict_logistic_regression(const float* weights, const float* X_test, int m_test, int n, int return_prob, float* predictions);

#endif
