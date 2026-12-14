#ifndef PCA_H
#define PCA_H

/**
 * Principal component analysis: describe samples with fewer numbers while
 * keeping as much of their variation as possible.
 *
 * The functions return 0 on success and -1 on error.
 */

/**
 * Find the `count` directions in which X (m x n) varies the most.
 * - means: output, mean of each feature (length n)
 * - components: output, one unit-length direction per row (count x n), with the
 *   most important first
 * - variances: output, variance of X along each direction (length count)
 */
int train_pca(const float* X, int m, int n, int count, float* means, float* components, float* variances);

/**
 * Convert X (m x n) into its position along each component, out (m x count).
 */
int transform_pca(const float* means, const float* components, int count, const float* X, int m, int n, float* out);

/**
 * Convert positions (m x count) back into an approximation of the original
 * samples, out (m x n).
 */
int inverse_transform_pca(const float* means, const float* components, int count, const float* positions, int m, int n, float* out);

#endif
