#ifndef DATA_H
#define DATA_H

/**
 * Load a CSV file of numbers into a newly-allocated row-major matrix.
 * Set has_header to non-zero to skip the first line. Free *data with free().
 */
int load_csv(const char* filename, int has_header, float** data, int* rows, int* cols);

/**
 * Shuffle the rows of a matrix in-place. Call seed_random() (utils.h) first
 * for a repeatable order.
 */
int shuffle_data(float* data, int rows, int cols);

/**
 * Split the rows into newly-allocated train and test matrices.
 * Free both with free().
 */
int split_data(const float* data, int rows, int cols, float trainRatio, float** xTrain, float** xTest, int* trainRows, int* testRows);

/**
 * Copy `count` neighbouring columns, starting at firstCol, into out
 * (rows x count). Used to separate the features from the target.
 */
int copy_columns(const float* data, int rows, int cols, int firstCol, int count, float* out);

#endif
