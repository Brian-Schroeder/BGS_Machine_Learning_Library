#include <stdlib.h>
#include <string.h>
#include "linear_model.h"

int train_linear_model(const float* X, const float* y, int m, int n, float alpha, int iterations, Activation activation, float* weights) {
    if (X == NULL || y == NULL || weights == NULL || m <= 0 || n <= 0) {
        return -1;
    }

    /* put a column of ones in front of X, so weights[0] is the intercept */
    size_t width = (size_t)n + 1;
    float* withOnes = malloc((size_t)m * width * sizeof(float));
    if (withOnes == NULL) {
        return -1;
    }
    for (int i = 0; i < m; i++) {
        withOnes[i * width] = 1.0f;
        memcpy(withOnes + i * width + 1, X + (size_t)i * n, (size_t)n * sizeof(float));
    }

    for (int j = 0; j <= n; j++) {
        weights[j] = 0.0f;
    }

    int status = gradient_descent(weights, withOnes, y, m, n + 1, alpha, iterations, activation);
    free(withOnes);
    return status;
}

int predict_linear_model(const float* weights, const float* X, int m, int n, Activation activation, float* predictions) {
    if (weights == NULL || X == NULL || predictions == NULL || m <= 0 || n <= 0) {
        return -1;
    }

    for (int i = 0; i < m; i++) {
        const float* row = X + (size_t)i * n;
        double sum = weights[0];
        for (int j = 0; j < n; j++) {
            sum += (double)weights[j + 1] * row[j];
        }
        predictions[i] = activation != NULL ? activation((float)sum) : (float)sum;
    }
    return 0;
}
