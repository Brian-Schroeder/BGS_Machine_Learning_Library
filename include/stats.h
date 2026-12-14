#ifndef STATS_H
#define STATS_H

/**
 * Mean of the data. Returns NAN if the arguments are invalid.
 */
float getMean(const float* data, int size);

/**
 * Population variance (divides by n). Returns NAN if the arguments are invalid.
 */
float variance(const float* data, int size);

/**
 * Sample standard deviation (divides by n - 1). Returns NAN if size < 2.
 */
float standard_deviation(const float* data, int size);

/**
 * Scale one array into [0, 1]. Returns 0 on success, -1 on error.
 */
int min_max_normalize(const float* data, int size, float* normalized);

/**
 * Scale one array to mean 0 and standard deviation 1.
 * Returns 0 on success, -1 on error.
 */
int z_score_normalize(const float* data, int size, float* normalized);

/**
 * Mean and standard deviation of every column of a (rows x cols) matrix.
 * Returns 0 on success, -1 on error.
 */
int column_stats(const float* X, int rows, int cols, float* means, float* stdDevs);

/**
 * Z-score normalize every column in-place with the given column stats. Get the
 * stats from the training set and use them for the test set too.
 * Returns 0 on success, -1 on error.
 */
int normalize_columns(float* X, int rows, int cols, const float* means, const float* stdDevs);

#endif
