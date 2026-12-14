#ifndef KMEANS_H
#define KMEANS_H

/**
 * K-means clustering: sort samples into k groups without any labels.
 *
 * The functions return 0 on success and -1 on error.
 */

/**
 * Find the centers of k clusters in X (m x n) and write them into centroids
 * (k x n). Normalize the features first. Call seed_random() (utils.h) first for
 * a repeatable result.
 */
int train_kmeans(const float* X, int m, int n, int k, int iterations, float* centroids);

/**
 * Write the index of the nearest centroid, 0 to k - 1, for each row of X_test
 * into clusters (length m_test).
 */
int predict_kmeans(const float* centroids, int k, const float* X_test, int m_test, int n, float* clusters);

/**
 * Sum of the squared distances from each sample to its nearest centroid. Lower
 * means tighter clusters. Returns NAN if the arguments are invalid.
 */
float kmeans_inertia(const float* centroids, int k, const float* X, int m, int n);

#endif
