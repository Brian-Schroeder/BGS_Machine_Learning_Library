#include <math.h>
#include <stdlib.h>
#include "../include/optimizer.h"

/**
 * Dot product of one row of X with the weights.
 */
static double weightedSum(const float* row, const float* weights, int n) {
    double sum = 0.0;
    for (int j = 0; j < n; j++) {
        sum += (double)row[j] * weights[j];
    }
    return sum;
}

/**
 * Gradient descent optimizer.
 *
 * Parameters:
 * - weights: model parameters (length n) updated in-place. Set them to a
 *   starting point first, usually all 0.
 * - X: feature matrix in row-major order (m samples x n features)
 * - y: labels (length m)
 * - m: number of training samples
 * - n: number of features / parameters
 * - alpha: learning rate
 * - iterations: number of iterations to run
 * - activation: function applied to X * weights to get a prediction, or NULL
 *   to use X * weights as it is
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if memory runs out, or if the weights stop being
 *   finite numbers. The last one means alpha is too large for the data:
 *   lower it or normalize the features.
 *
 * Behaviour:
 * - Every iteration does weights -= alpha * gradient, where
 *   gradient = X^T * (prediction - y) / m, using all m samples.
 * - That one formula is the gradient of compute_cost() when activation is
 *   NULL, and of binary_cross_entropy_loss() when activation is sigmoid.
 * - It has no intercept. For one, give X a column of ones, as the models do.
 */
int gradient_descent(float* weights, const float* X, const float* y, int m, int n, float alpha, int iterations, Activation activation) {
    if (weights == NULL || X == NULL || y == NULL || m <= 0 || n <= 0) {
        return -1;
    }
    if (!(alpha > 0.0f) || iterations < 0) {
        return -1;
    }

    double* gradient = malloc((size_t)n * sizeof(double));
    if (gradient == NULL) {
        return -1;
    }

    for (int iteration = 0; iteration < iterations; iteration++) {
        for (int j = 0; j < n; j++) {
            gradient[j] = 0.0;
        }

        for (int i = 0; i < m; i++) {
            const float* row = X + (size_t)i * n;
            double prediction = weightedSum(row, weights, n);
            if (activation != NULL) {
                prediction = activation((float)prediction);
            }
            double error = prediction - y[i];
            for (int j = 0; j < n; j++) {
                gradient[j] += error * row[j];
            }
        }

        for (int j = 0; j < n; j++) {
            weights[j] = (float)(weights[j] - alpha * gradient[j] / m);
            if (!isfinite(weights[j])) {
                free(gradient);
                return -1;
            }
        }
    }

    free(gradient);
    return 0;
}

/**
 * Compute the linear regression training cost for given weights:
 * sum((X * weights - y)^2) / (2 * m).
 *
 * This is half the mean squared error. The half cancels the 2 that appears
 * when it is differentiated, which keeps the gradient simple.
 *
 * Parameters:
 * - weights: model parameters (length n)
 * - X: feature matrix in row-major order (m x n)
 * - y: labels (length m)
 * - m: number of samples
 * - n: number of features
 *
 * Returns:
 * - numeric cost (float) indicating model error over the dataset.
 * - NAN if a pointer is NULL or a size is <= 0.
 */
float compute_cost(const float* weights, const float* X, const float* y, int m, int n) {
    if (weights == NULL || X == NULL || y == NULL || m <= 0 || n <= 0) {
        return NAN;
    }

    double sum = 0.0;
    for (int i = 0; i < m; i++) {
        double error = weightedSum(X + (size_t)i * n, weights, n) - y[i];
        sum += error * error;
    }
    return (float)(sum / (2.0 * m));
}
