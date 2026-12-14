#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "../../include/utils.h"
#include "../../include/models/kmeans.h"
#include "model_utils.h"

/**
 * Index of the centroid closest to a sample, and the squared distance to it.
 */
static int nearestCentroid(const float* centroids, int k, const float* row, int n, double* distance) {
    int nearest = 0;
    *distance = squared_distance(row, centroids, n);
    for (int c = 1; c < k; c++) {
        double d = squared_distance(row, centroids + (size_t)c * n, n);
        if (d < *distance) {
            *distance = d;
            nearest = c;
        }
    }
    return nearest;
}

/**
 * Pick k samples as the starting centroids, using k-means++.
 *
 * The first is random. The chance of picking each sample after that is
 * proportional to its squared distance from the nearest centroid so far, which
 * spreads them out. distances is working space for m numbers.
 */
static void pickCentroids(const float* X, int m, int n, int k, double* distances, float* centroids) {
    int picked = random_int(m);
    for (int c = 0; c < k; c++) {
        if (c > 0) {
            double total = 0.0;
            for (int i = 0; i < m; i++) {
                total += distances[i];
            }
            /* walk along the samples until `target` of the total is used up */
            double target = random_float(0.0f, 1.0f) * total;
            picked = random_int(m); /* if they're all on a centroid already */
            for (int i = 0; i < m && total > 0.0; i++) {
                if (distances[i] > 0.0) {
                    picked = i;
                    if (target < distances[i]) {
                        break;
                    }
                    target -= distances[i];
                }
            }
        }

        float* centroid = centroids + (size_t)c * n;
        memcpy(centroid, X + (size_t)picked * n, (size_t)n * sizeof(float));
        for (int i = 0; i < m; i++) {
            double d = squared_distance(X + (size_t)i * n, centroid, n);
            if (c == 0 || d < distances[i]) {
                distances[i] = d;
            }
        }
    }
}

/**
 * Find k clusters with Lloyd's algorithm.
 *
 * Repeats two steps until nothing changes: put every sample in the cluster with
 * the nearest centroid, then move every centroid to the mean of its samples.
 *
 * Parameters:
 * - X: samples in row-major order (m x n)
 * - m: number of samples
 * - n: number of features
 * - k: number of clusters
 * - iterations: most times to repeat the steps, e.g. 300
 * - centroids: output matrix (k x n)
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if k > m, if X contains NAN or infinity, or if
 *   memory runs out.
 *
 * Notes:
 * - The result depends on the random starting points, and can be a poor one.
 *   Run it a few times and keep the centroids with the lowest kmeans_inertia().
 *
 * Complexity:
 * - Time: O(iterations * m * n * k).
 */
int train_kmeans(const float* X, int m, int n, int k, int iterations, float* centroids) {
    if (X == NULL || centroids == NULL || m <= 0 || n <= 0 || k <= 0 || k > m || iterations < 0) {
        return -1;
    }
    if (!all_finite(X, (size_t)m * n)) {
        return -1;
    }

    size_t size = (size_t)k * n;
    double* distances = malloc((size_t)m * sizeof(double));
    int* clusters = malloc((size_t)m * sizeof(int));
    int* counts = malloc((size_t)k * sizeof(int));
    double* sums = malloc(size * sizeof(double));
    if (distances == NULL || clusters == NULL || counts == NULL || sums == NULL) {
        free(distances);
        free(clusters);
        free(counts);
        free(sums);
        return -1;
    }

    pickCentroids(X, m, n, k, distances, centroids);
    for (int i = 0; i < m; i++) {
        clusters[i] = -1;
    }

    for (int iteration = 0; iteration < iterations; iteration++) {
        int changed = 0;
        for (int i = 0; i < m; i++) {
            int nearest = nearestCentroid(centroids, k, X + (size_t)i * n, n, &distances[i]);
            if (nearest != clusters[i]) {
                clusters[i] = nearest;
                changed = 1;
            }
        }
        if (!changed) {
            break;
        }

        for (int c = 0; c < k; c++) {
            counts[c] = 0;
        }
        for (size_t j = 0; j < size; j++) {
            sums[j] = 0.0;
        }
        for (int i = 0; i < m; i++) {
            counts[clusters[i]]++;
            for (int j = 0; j < n; j++) {
                sums[(size_t)clusters[i] * n + j] += X[(size_t)i * n + j];
            }
        }

        for (int c = 0; c < k; c++) {
            float* centroid = centroids + (size_t)c * n;
            if (counts[c] > 0) {
                for (int j = 0; j < n; j++) {
                    centroid[j] = (float)(sums[(size_t)c * n + j] / counts[c]);
                }
                continue;
            }

            /* nothing is closest to this centroid, so move it to the sample that
               is furthest from its own */
            int furthest = 0;
            for (int i = 1; i < m; i++) {
                if (distances[i] > distances[furthest]) {
                    furthest = i;
                }
            }
            memcpy(centroid, X + (size_t)furthest * n, (size_t)n * sizeof(float));
            distances[furthest] = 0.0; /* so the next empty one picks another */
        }
    }

    free(distances);
    free(clusters);
    free(counts);
    free(sums);
    return 0;
}

/**
 * Find which cluster each sample belongs to.
 *
 * Parameters:
 * - centroids: cluster centers from training (k x n)
 * - k: number of clusters
 * - X_test: samples (m_test x n)
 * - m_test: number of samples
 * - n: number of features
 * - clusters: output array of length m_test, each from 0 to k - 1
 *
 * Returns:
 * - 0 on success, -1 on invalid arguments or if X_test contains NAN or infinity.
 */
int predict_kmeans(const float* centroids, int k, const float* X_test, int m_test, int n, float* clusters) {
    if (centroids == NULL || X_test == NULL || clusters == NULL || k <= 0 || m_test <= 0 || n <= 0) {
        return -1;
    }
    if (!all_finite(X_test, (size_t)m_test * n)) {
        return -1;
    }

    double distance;
    for (int i = 0; i < m_test; i++) {
        clusters[i] = (float)nearestCentroid(centroids, k, X_test + (size_t)i * n, n, &distance);
    }
    return 0;
}

/**
 * Sum of the squared distances from each sample to its nearest centroid.
 *
 * Parameters:
 * - centroids: cluster centers (k x n)
 * - k: number of clusters
 * - X: samples (m x n)
 * - m: number of samples
 * - n: number of features
 *
 * Returns:
 * - the sum as a float, or NAN if the arguments are invalid.
 *
 * Notes:
 * - It always falls as k grows. A good k is often where it stops falling fast.
 */
float kmeans_inertia(const float* centroids, int k, const float* X, int m, int n) {
    if (centroids == NULL || X == NULL || k <= 0 || m <= 0 || n <= 0) {
        return NAN;
    }

    double sum = 0.0;
    double distance;
    for (int i = 0; i < m; i++) {
        nearestCentroid(centroids, k, X + (size_t)i * n, n, &distance);
        sum += distance;
    }
    return (float)sum;
}
