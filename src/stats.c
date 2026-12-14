#include <math.h>
#include <stddef.h>
#include "../include/stats.h"

/**
 * Sum of (x_i - mean)^2 for `size` values that are `stride` elements apart.
 * Also stores the mean. A stride of 1 reads an ordinary array, and a stride of
 * `cols` reads one column of a row-major matrix.
 */
static double sumSquaredDiffs(const float* data, int size, int stride, double* mean) {
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum += data[(size_t)i * stride];
    }
    *mean = sum / size;

    double sumSquaredDiff = 0.0;
    for (int i = 0; i < size; i++) {
        double diff = data[(size_t)i * stride] - *mean;
        sumSquaredDiff += diff * diff;
    }
    return sumSquaredDiff;
}

/**
 * data = An array of floats
 * size = the number of elements in the array "data"
 *
 * Returns NAN if data is NULL or size <= 0.
 */
float getMean(const float* data, int size) {
    if (data == NULL || size <= 0) {
        return NAN;
    }
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum += data[i];
    }
    return (float)(sum / size);
}

/**
 * Variance = (1/n) * (top of summation(n))(summation symbol)(bottom of summation: i=1) ((x_i - mean)^2)
 *
 * Returns NAN if data is NULL or size <= 0.
 */
float variance(const float* data, int size) {
    if (data == NULL || size <= 0) {
        return NAN;
    }
    double mean;
    return (float)(sumSquaredDiffs(data, size, 1, &mean) / size);
}

/**
 * sqrt((summation((x_i - mean)^2)) / (n - 1))
 *
 * This is the sample standard deviation. It divides by n - 1 where variance()
 * divides by n, so it is slightly larger than sqrt(variance()).
 *
 * Returns NAN if data is NULL or size < 2.
 */
float standard_deviation(const float* data, int size) {
    if (data == NULL || size < 2) {
        return NAN;
    }
    double mean;
    return (float)sqrt(sumSquaredDiffs(data, size, 1, &mean) / (size - 1));
}

/**
 * Min-max normalize an array into the range [0,1].
 *
 * Parameters:
 * - data: input array of length `size`
 * - size: number of elements
 * - normalized: output buffer (length `size`) where normalized values are
 *   written. May be the same array as data.
 *
 * Returns:
 * - 0 on success.
 * - -1 if a pointer is NULL, size <= 0, or data contains NAN or infinity.
 *
 * Notes:
 * - If every value is the same there is no range to scale by, so the output
 *   is all 0.
 */
int min_max_normalize(const float* data, int size, float* normalized) {
    if (data == NULL || normalized == NULL || size <= 0) {
        return -1;
    }

    for (int i = 0; i < size; i++) {
        if (!isfinite(data[i])) {
            return -1;
        }
    }

    float min = data[0];
    float max = data[0];
    for (int i = 1; i < size; i++) {
        if (data[i] < min) min = data[i];
        if (data[i] > max) max = data[i];
    }

    double range = (double)max - min;
    for (int i = 0; i < size; i++) {
        normalized[i] = range > 0.0 ? (float)(((double)data[i] - min) / range) : 0.0f;
    }
    return 0;
}

/**
 * Z-score normalize an array: (x - mean) / stddev.
 *
 * Parameters:
 * - data: input array of length `size`
 * - size: number of elements
 * - normalized: output buffer (length `size`) where normalized values are
 *   written. May be the same array as data.
 *
 * Returns:
 * - 0 on success, -1 if a pointer is NULL or size <= 0.
 *
 * Notes:
 * - If every value is the same the stddev is 0, so the output is all 0.
 */
int z_score_normalize(const float* data, int size, float* normalized) {
    if (data == NULL || normalized == NULL || size <= 0) {
        return -1;
    }

    float mean;
    float stdDev;
    column_stats(data, size, 1, &mean, &stdDev);

    for (int i = 0; i < size; i++) {
        normalized[i] = data[i];
    }
    return normalize_columns(normalized, size, 1, &mean, &stdDev);
}

/**
 * Compute the mean and sample standard deviation of every column.
 *
 * Parameters:
 * - X: matrix in row-major order (rows x cols)
 * - rows: number of rows
 * - cols: number of columns
 * - means: output array of length `cols`
 * - stdDevs: output array of length `cols`. A column with only one distinct
 *   value gets exactly 0.
 *
 * Returns:
 * - 0 on success, -1 if a pointer is NULL or a size is <= 0.
 */
int column_stats(const float* X, int rows, int cols, float* means, float* stdDevs) {
    if (X == NULL || means == NULL || stdDevs == NULL || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int c = 0; c < cols; c++) {
        int constant = 1;
        for (int r = 1; r < rows; r++) {
            if (X[(size_t)r * cols + c] != X[c]) {
                constant = 0;
                break;
            }
        }
        if (constant) {
            /* set these directly so rounding can't make the stddev non-zero */
            means[c] = X[c];
            stdDevs[c] = 0.0f;
            continue;
        }

        double mean;
        double sumSquaredDiff = sumSquaredDiffs(X + c, rows, cols, &mean);
        means[c] = (float)mean;
        stdDevs[c] = (float)sqrt(sumSquaredDiff / (rows - 1));
    }
    return 0;
}

/**
 * Z-score normalize every column of a matrix in-place with known column stats.
 *
 * Parameters:
 * - X: matrix in row-major order (rows x cols), updated in-place
 * - rows: number of rows
 * - cols: number of columns
 * - means: mean of each column (length `cols`), from column_stats()
 * - stdDevs: standard deviation of each column (length `cols`)
 *
 * Returns:
 * - 0 on success, -1 if a pointer is NULL or a size is <= 0.
 *
 * Notes:
 * - A column with a stddev of 0 becomes all 0, because it carries no information.
 */
int normalize_columns(float* X, int rows, int cols, const float* means, const float* stdDevs) {
    if (X == NULL || means == NULL || stdDevs == NULL || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; r++) {
        float* row = X + (size_t)r * cols;
        for (int c = 0; c < cols; c++) {
            row[c] = stdDevs[c] != 0.0f ? (row[c] - means[c]) / stdDevs[c] : 0.0f;
        }
    }
    return 0;
}
