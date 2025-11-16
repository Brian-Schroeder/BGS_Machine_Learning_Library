#ifndef LINALG_H
#define LINALG_H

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
  float** data;

  /**
   * Rep invariant:
   * - rows > 0
   * - cols > 0
   * - data != NULL
   * - data points to at least 'rows' pointers, each pointing to at least
   *   'cols' floats.
   */
} Matrix;

/**
 * ##################################
 * Vector Operations
 * ##################################
 */

 /**
  * 
  */
int dotProduct(float* a, float* b, int size);

/**
 * 
 */
void vectorAdd(float* a, float* b, float* result, int size);

/**
 * 
 */
void scalarMultiplyVector(float scalar, float* v, float* result, int size);

/**
 * ###################################
 * Matrix operations
 * ###################################
 */

 /**
  * 
  */
void matrixMultiply(float** A, float** B, float** result, int rowsA, int colsA, int colsB);

/**
 * 
 */
void transposeMatrix(float** A, float** result, int rows, int cols);

/**
 * for small matricies
 */
int inverse_matrix(float** A, float** result, int n);

#endif