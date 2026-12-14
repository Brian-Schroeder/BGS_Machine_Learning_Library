#ifndef LINEAR_MODEL_H
#define LINEAR_MODEL_H

#include "../../include/optimizer.h"

/**
 * Code shared by linear and logistic regression. Both predict from
 * weights[0] + weights[1] * x[0] + ... + weights[n] * x[n - 1], and logistic
 * regression then puts the result through a sigmoid.
 *
 * This header is internal to the library.
 */

/**
 * Train n + 1 weights with gradient descent, starting from 0.
 * Returns 0 on success, -1 on error.
 */
int train_linear_model(const float* X, const float* y, int m, int n, float alpha, int iterations, Activation activation, float* weights);

/**
 * Write activation(weights[0] + weights[1..n] . row) for each row of X.
 * Returns 0 on success, -1 on error.
 */
int predict_linear_model(const float* weights, const float* X, int m, int n, Activation activation, float* predictions);

#endif
