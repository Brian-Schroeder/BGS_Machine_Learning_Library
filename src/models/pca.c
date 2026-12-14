#include <math.h>
#include <stdlib.h>
#include "../../include/models/pca.h"
#include "model_utils.h"

/**
 * The Jacobi method normally needs fewer than 10 sweeps.
 */
#define MAX_SWEEPS 100

/**
 * Find the eigenvalues and eigenvectors of a symmetric matrix.
 *
 * Uses the Jacobi method: keep rotating the matrix to turn one off-diagonal
 * element into 0, until they are all 0 up to rounding. The diagonal then holds
 * the eigenvalues, and all the rotations combined hold the eigenvectors.
 *
 * Parameters:
 * - a: symmetric matrix (n x n). Ends up with the eigenvalues on its diagonal.
 * - n: number of rows and columns
 * - vectors: output matrix (n x n). Row i is the unit-length eigenvector that
 *   belongs to eigenvalue a[i * n + i].
 */
static void findEigenvectors(double* a, size_t n, double* vectors) {
    double total = 0.0;
    for (size_t i = 0; i < n * n; i++) {
        vectors[i] = i % (n + 1) == 0 ? 1.0 : 0.0;
        total += a[i] * a[i];
    }

    for (int sweep = 0; sweep < MAX_SWEEPS; sweep++) {
        double offDiagonal = 0.0;
        for (size_t p = 0; p < n; p++) {
            for (size_t q = p + 1; q < n; q++) {
                offDiagonal += a[p * n + q] * a[p * n + q];
            }
        }
        if (offDiagonal <= 1e-30 * total) {
            return;
        }

        for (size_t p = 0; p < n; p++) {
            for (size_t q = p + 1; q < n; q++) {
                double apq = a[p * n + q];
                if (apq == 0.0) {
                    continue;
                }

                /* t is the tangent of the angle that makes a[p][q] zero */
                double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + hypot(theta, 1.0));
                double cosine = 1.0 / sqrt(t * t + 1.0);
                double sine = t * cosine;

                for (size_t i = 0; i < n; i++) {
                    double aip = a[i * n + p];
                    double aiq = a[i * n + q];
                    a[i * n + p] = cosine * aip - sine * aiq;
                    a[i * n + q] = sine * aip + cosine * aiq;
                }
                for (size_t i = 0; i < n; i++) {
                    double api = a[p * n + i];
                    double aqi = a[q * n + i];
                    a[p * n + i] = cosine * api - sine * aqi;
                    a[q * n + i] = sine * api + cosine * aqi;

                    double vpi = vectors[p * n + i];
                    double vqi = vectors[q * n + i];
                    vectors[p * n + i] = cosine * vpi - sine * vqi;
                    vectors[q * n + i] = sine * vpi + cosine * vqi;
                }
            }
        }
    }
}

/**
 * Find the principal components of a dataset.
 *
 * They are the eigenvectors of the covariance matrix, sorted by eigenvalue. The
 * eigenvalue is the variance of the data along that direction.
 *
 * Parameters:
 * - X: samples in row-major order (m x n)
 * - m: number of samples, at least 2
 * - n: number of features
 * - count: number of components to find, at most n
 * - means: output array of length n
 * - components: output matrix (count x n)
 * - variances: output array of length count
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if X contains NAN or infinity, or if memory runs
 *   out.
 *
 * Notes:
 * - Normalize the features first if they have different units. Otherwise the
 *   one with the largest numbers has the most variance and dominates.
 * - A direction and its opposite are equally good. The one whose largest
 *   element is positive is used, so results are repeatable.
 *
 * Complexity:
 * - Time: O(m * n^2 + n^3).
 */
int train_pca(const float* X, int m, int n, int count, float* means, float* components, float* variances) {
    if (X == NULL || means == NULL || components == NULL || variances == NULL) {
        return -1;
    }
    if (m < 2 || n <= 0 || count <= 0 || count > n || !all_finite(X, (size_t)m * n)) {
        return -1;
    }

    size_t width = (size_t)n;
    double* center = calloc(width, sizeof(double));
    double* covariance = calloc(width * width, sizeof(double));
    double* vectors = malloc(width * width * sizeof(double));
    if (center == NULL || covariance == NULL || vectors == NULL) {
        free(center);
        free(covariance);
        free(vectors);
        return -1;
    }

    for (int i = 0; i < m; i++) {
        for (size_t j = 0; j < width; j++) {
            center[j] += X[i * width + j];
        }
    }
    for (size_t j = 0; j < width; j++) {
        center[j] /= m;
        means[j] = (float)center[j];
    }

    /* the matrix is symmetric: fill one half, then copy it to the other */
    for (int i = 0; i < m; i++) {
        const float* row = X + i * width;
        for (size_t p = 0; p < width; p++) {
            double diff = row[p] - center[p];
            for (size_t q = p; q < width; q++) {
                covariance[p * width + q] += diff * (row[q] - center[q]);
            }
        }
    }
    for (size_t p = 0; p < width; p++) {
        for (size_t q = p; q < width; q++) {
            covariance[p * width + q] /= m - 1;
            covariance[q * width + p] = covariance[p * width + q];
        }
    }

    findEigenvectors(covariance, width, vectors);

    for (int c = 0; c < count; c++) {
        /* take the largest eigenvalue that is left */
        size_t best = 0;
        for (size_t j = 1; j < width; j++) {
            if (covariance[j * width + j] > covariance[best * width + best]) {
                best = j;
            }
        }
        const double* vector = vectors + best * width;
        double variance = covariance[best * width + best];
        covariance[best * width + best] = -INFINITY; /* taken */

        double largest = 0.0;
        for (size_t j = 0; j < width; j++) {
            if (fabs(vector[j]) > fabs(largest)) {
                largest = vector[j];
            }
        }
        for (size_t j = 0; j < width; j++) {
            components[c * width + j] = (float)(largest < 0.0 ? -vector[j] : vector[j]);
        }
        variances[c] = variance > 0.0 ? (float)variance : 0.0f; /* rounding can give -1e-17 */
    }

    free(center);
    free(covariance);
    free(vectors);
    return 0;
}

/**
 * Describe samples by their position along each component.
 *
 * Parameters:
 * - means, components: from train_pca()
 * - count: number of components
 * - X: samples (m x n)
 * - m: number of samples
 * - n: number of features
 * - out: output matrix (m x count). Must not overlap X.
 *
 * Returns:
 * - 0 on success, -1 on invalid arguments.
 */
int transform_pca(const float* means, const float* components, int count, const float* X, int m, int n, float* out) {
    if (means == NULL || components == NULL || X == NULL || out == NULL || out == X) {
        return -1;
    }
    if (count <= 0 || m <= 0 || n <= 0) {
        return -1;
    }

    for (int i = 0; i < m; i++) {
        const float* row = X + (size_t)i * n;
        for (int c = 0; c < count; c++) {
            const float* component = components + (size_t)c * n;
            double sum = 0.0;
            for (int j = 0; j < n; j++) {
                sum += ((double)row[j] - means[j]) * component[j];
            }
            out[(size_t)i * count + c] = (float)sum;
        }
    }
    return 0;
}

/**
 * Rebuild samples from their positions. The result is exact up to rounding if
 * count == n, and otherwise loses the variation along the missing components.
 *
 * Parameters:
 * - means, components: from train_pca()
 * - count: number of components
 * - positions: output of transform_pca() (m x count)
 * - m: number of samples
 * - n: number of features
 * - out: output matrix (m x n). Must not overlap positions.
 *
 * Returns:
 * - 0 on success, -1 on invalid arguments.
 */
int inverse_transform_pca(const float* means, const float* components, int count, const float* positions, int m, int n, float* out) {
    if (means == NULL || components == NULL || positions == NULL || out == NULL || out == positions) {
        return -1;
    }
    if (count <= 0 || m <= 0 || n <= 0) {
        return -1;
    }

    for (int i = 0; i < m; i++) {
        const float* position = positions + (size_t)i * count;
        for (int j = 0; j < n; j++) {
            double sum = means[j];
            for (int c = 0; c < count; c++) {
                sum += (double)position[c] * components[(size_t)c * n + j];
            }
            out[(size_t)i * n + j] = (float)sum;
        }
    }
    return 0;
}
