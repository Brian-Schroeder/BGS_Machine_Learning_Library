#ifndef LINALG_H
#define LINALG_H

/**
 * Every matrix in this library is a flat array of floats in row-major order:
 * the element at row r, column c of a matrix with `cols` columns is
 * data[r * cols + c].
 *
 * Every function here returns 0 on success and -1 on error.
 */

typedef struct {
  int length;
  float* data;

  /**
   * Rep invariant:
   * - length > 0
   * - data != NULL
   * - data points to at least 'length' floats
   */
} Vector;

typedef struct {
  int rows;
  int cols;
  float* data;

  /**
   * Rep invariant:
   * - rows > 0
   * - cols > 0
   * - data != NULL
   * - data points to at least 'rows * cols' floats in row-major order
   */
} Matrix;

/**
 * ##################################
 * Vector Operations
 * ##################################
 */

/**
 * *out = a . b
 */
int dotProduct(const float* a, const float* b, int size, float* out);

/**
 * out = a + b
 */
int vectorAdd(const float* a, const float* b, int size, float* out);

/**
 * out = scalar * v
 */
int scalarMultiplyVector(float scalar, const float* v, int size, float* out);

/**
 * out = a - b
 */
int vectorSub(const float* a, const float* b, int size, float* out);

/**
 * *out = ||v|| (Euclidean length)
 */
int vectorNorm(const float* v, int size, float* out);

/**
 * out = v / ||v||. Fails on the zero vector.
 */
int vectorScaleToUnit(const float* v, int size, float* out);

/**
 * ###################################
 * Matrix operations
 * ###################################
 */

/**
 * out = a + b, all (rows x cols)
 */
int matrixAdd(const float* a, const float* b, int rows, int cols, float* out);

/**
 * out = a - b, all (rows x cols)
 */
int matrixSub(const float* a, const float* b, int rows, int cols, float* out);

/**
 * out = a * b, where a is (rowsA x colsA), b is (colsA x colsB) and
 * out is (rowsA x colsB)
 */
int matrixMultiply(const float* a, const float* b, int rowsA, int colsA, int colsB, float* out);

/**
 * out = a^T, where a is (rows x cols) and out is (cols x rows)
 */
int transposeMatrix(const float* a, int rows, int cols, float* out);

/**
 * out = a^-1, both (n x n), for small matrices. Fails if a is singular.
 */
int inverse_matrix(const float* a, int n, float* out);

#endif
