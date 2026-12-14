#ifndef OPTIMIZER_H
#define OPTIMIZER_H

/**
 * Function applied to X * weights to get a prediction, e.g. sigmoid.
 */
typedef float (*Activation)(float);

/**
 * Batch gradient descent, updating weights in-place. Pass NULL as the
 * activation for linear regression, or sigmoid for logistic regression.
 * Returns 0 on success, -1 on error or if the weights diverge.
 */
int gradient_descent(float* weights, const float* X, const float* y, int m, int n, float alpha, int iterations, Activation activation);

/**
 * Linear regression cost: sum((X * weights - y)^2) / (2 * m).
 * Returns NAN if the arguments are invalid.
 */
float compute_cost(const float* weights, const float* X, const float* y, int m, int n);

#endif
