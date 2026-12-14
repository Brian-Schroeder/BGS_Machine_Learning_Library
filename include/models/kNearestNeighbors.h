#ifndef K_NEAREST_NEIGHBORS_H
#define K_NEAREST_NEIGHBORS_H

/**
 * Straight-line distance between two points.
 * Returns NAN if the arguments are invalid.
 */
float euclidean_distance(const float* a, const float* b, int size);

/**
 * Label each row of X_test (m_test x n) by a majority vote of the k closest
 * rows of X_train (m_train x n). Returns 0 on success, -1 on error.
 */
int predict_knn(const float* X_train, const float* y_train, int m_train, const float* X_test, int m_test, int n, int k, float* predictions);

#endif
