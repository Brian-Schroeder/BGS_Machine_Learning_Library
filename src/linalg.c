#include <stdio.h>
#include <math.h>

/**
 * ##################################
 * Vector Operations
 * ##################################
 */

/**
 * Compute the dot product of two vectors.
 *
 * Parameters:
 * - a: pointer to first vector (length `size`).
 * - b: pointer to second vector (length `size`).
 * - size: number of elements in each vector.
 * - out: pointer to float where the result will be stored.
 *
 * Returns:
 * - 0 on success.
 * - -1 on error (invalid arguments).
 *
 * Notes / edge cases:
 * - Caller must ensure `a` and `b` are valid and `size > 0`.
 * 
 * 
 * Preconditions: 
 * - a != NULL.
 * - b != NULL.
 * - out != NULL.
 * - size > 0.
 * - Both vectors must contain at least 'size' elements.
 * 
 * Postconditions:
 * - '*out' contains the computed dot product.
 * 
 * Error Conditions:
 * - Returns -1 if inputs are invalid (e.g., NULL pointers or non-positive size).
 * - Behavior undefined if a and b overlap in memory.
 * 
 * Side Effects:
 * - None.
 * 
 * Complexity:
 * - Time: O(size).
 */
int dotProduct (float* a, float* b, int size, float* out) {
    /*
     * Error checking
     */
    if (a == NULL || b == NULL || out == NULL) {
        return -1;
    }
    if (size <= 0) {
        return -1;
    }

    /*
     * Dot product
     */
    *out = 0.0f;
    for (int i = 0; i < size; i++) {
        *out += a[i] * b[i];
    }

    /*
     * execution successful
     */
    return 0;
}

/**
 * Element-wise addition of two vectors: result = a + b.
 *
 * Parameters:
 * - a: first input vector (length `size`).
 * - b: second input vector (length `size`).
 * - out: out vector (length `size`) where the sum will be written.
 * - size: number of elements.
 *
 * Returns:
 * - 0 on success.
 * - -1 on error (invalid arguments).
 * 
 * Preconditions: 
 * - a != NULL.
 * - b != NULL.
 * - out != NULL.
 * - size > 0.
 * - a, b, and out vectors must contain at least 'size' elements.
 * - out must point to writable memory.
 * 
 * Postconditions:
 * - For all i in [0, size), out[i] == a[i] + b[i].
 * 
 * Error Conditions:
 * - Returns -1 if a, b, or out are NULL.
 * - Returns -1 if size <= 0.
 * - Behavior undefined if memory regions overlap.
 * 
 * Side Effects:
 * - Writes results into 'out'.
 * 
 * Complexity:
 * - Time: O(size).
 */
int vectorAdd (float* a, float* b, int size, float* out) {
    /**
     * Error checking
     */
    if (a == NULL || b == NULL || out == NULL) {
        return -1;
    }
    if (size <= 0) {
        return -1;
    }

    /**
     * vector addition
     */
    for (int i = 0; i < size; i++) {
        out[i] = a[i] + b[i];
    }

    /**
     * execution successful
     */
    return 0;
}


/**
 * Multiply every element of a vector by a scalar.
 *
 * Parameters:
 * - scalar: multiplier.
 * - v: input vector (length `size`).
 * - out: output vector (length `size`).
 * - size: number of elements.
 *
 * Returns:
 * - 0 on success.
 * - -1 on error.
 * 
 * Preconditions: 
 * - v != NULL.
 * - out != NULL.
 * - size > 0.
 * - scalar is any real number.
 * - v and out vectors must contain at least 'size' elements.
 * - out must point to writable memory.
 * 
 * Postconditions:
 * - For all i in [0, size), out[i] == scalar * v[i].
 * 
 * Error Conditions:
 * - Returns -1 if v or out are NULL.
 * - Returns -1 if size <= 0.
 * - Behavior undefined if memory regions overlap.
 * 
 * Side Effects:
 * - Writes results into 'out'.
 * 
 * Complexity:
 * - Time: O(size).
 */
int scalarMultiplyVector (float scalar, float* v, int size, float* out) {
    /**
     * Error checking 
     */
    if (v == NULL || out == NULL) {
        return -1;
    }
    if (size <= 0) {
        return -1;
    }

    /**
     * Scalar multiplication
     */
    for (int i = 0; i < size; i++) {
        out[i] = scalar * v[i];
    }
    return 0;
}

/**
 * Subtract vector b[i] from vector a[i].
 *
 * Parameters:
 * - a: first input vector (length `size`).
 * - b: second input vector (length `size`).
 * - out: output vector (length `size`).
 * - size: number of elements.
 *
 * Returns:
 * - 0 on success.
 * - -1 on error.
 * 
 * Preconditions: 
 * - a != NULL.
 * - b != NULL.
 * - out != NULL.
 * - size > 0.
 * - a, b, and out vectors must contain at least 'size' elements.
 * - out must point to writable memory.
 * 
 * Postconditions:
 * - For all i in [0, size), out[i] == a[i] - b[i].
 * 
 * Error Conditions:
 * - Returns -1 if a, b, or out are NULL.
 * - Returns -1 if size <= 0.
 * - Behavior undefined if memory regions overlap.
 * 
 * Side Effects:
 * - Writes results into 'out'.
 * 
 * Complexity:
 * - Time: O(size).
 */
int vectorSub (float* a, float* b, int size, float* out) {
    if (a == NULL || b == NULL || out == NULL) {
        return -1;
    }
    if (size <= 0) {
        return -1;
    }

    /**
     * vector subtraction
     */
    for (int i = 0; i < size; i++) {
        out[i] = a[i] - b[i];
    }

    return 0;
}


/**
 * Compute the L2 norm (Euclidean norm) of vector v:
 * out = sqrt( v[0]^2 + v[1]^2 + ... + v[size-1]^2)
 *
 * Parameters:
 * - v: input vector (length `size`).
 * - out: pointer to float where the resulting norm will be stored.
 * - size: number of elements.
 *
 * Returns:
 * - 0 on success.
 * - -1 on error.
 * 
 * Preconditions: 
 * - v != NULL.
 * - out != NULL.
 * - size > 0.
 * - v must contain at least 'size' elements.
 * 
 * Postconditions:
 * - *out == sqrt( sum_{i=0}^{size-1} v[i] * v[i])
 * 
 * Error Conditions:
 * - Returns -1 if v or out are NULL.
 * - Returns -1 if size <= 0.
 * 
 * Side Effects:
 * - Writes results into *out.
 * 
 * Complexity:
 * - Time: O(size).
 */
int vectorNorm (float* v, int size, float* out) {
    if (v == NULL || out == NULL) {
        return -1;
    }
    if (size <= 0) {
        return -1;
    }

    *out = 0.0f;

    for (int i = 0; i < size; i++) {
        *out += v[i] * v[i];
    }

    *out = sqrtf(*out);

    return 0;
}

/**
 * Normalize vector v
 * 
 * Parameters:
 * - v: input vector (length `size`).
 * - out: output vector (length `size`) where normalized values will be stored.
 * - size: number of elements.
 *
 * Returns:
 * - 0 on success.
 * - -1 on error.
 * 
 * Preconditions: 
 * - v != NULL.
 * - out != NULL.
 * - size > 0.
 * - v must contain at least `size` elements.
 * 
 * Postconditions:
 * - for all i in [0, size), out[i] == v[i] / norm, 
 *   where norm = sqrt( sum(v[j] * v[j]) )
 * 
 * Error Conditions:
 * - Returns -1 if v or out are NULL.
 * - Returns -1 if size <= 0.
 * - Returns -1 if the computed norm is 0 (cannot normalize the zero vector).
 * 
 * Side Effects:
 * - Writes results into *out.
 * 
 * Complexity:
 * - Time: O(size).
 */
int vectorScaleToUnit (float* v, int size, float* out) {
    if (v == NULL || out == NULL || size <= 0) {
        return -1;
    }

    float norm = 0.0f;

    /* Call vectorNorm */
    if (vectorNorm(v, size, &norm) != 0) {
        return -1;
    }
    /* vectorNorm returned 0 */
    /* check for 0 vector, avoid div by 0 */
    if (norm == 0) {
        return -1;
    }
    /* scale to unit */
    for (int i = 0; i < size; i++) {
        out[i] = v[i] / norm;
    }

    return 0;
}

/**
 * ###################################
 * Matrix operations
 * ###################################
 */

/**
 * Element-wise addition of two matrices: out = a + b.
 * 
 * Parameters:
 * - a: input matrix in row-major order (length `rows * cols`).
 * - b: input matrix in row-major order (length `rows * cols`).
 * - rows: number of rows.
 * - cols: number of columns.
 * - out: output matrix (length `rows * cols`) where result values will be stored.
 * 
 * Returns:
 * - 0 on success.
 * - -1 on error.
 * 
 * Preconditions: 
 * - a != NULL.
 * - b != NULL.
 * - out != NULL.
 * - rows > 0.
 * - cols > 0.
 * - a must contain at least `rows * cols` elements.
 * - b must contain at least `rows * cols` elements.
 * 
 * Postconditions:
 * - For all r in [0, rows) and c in [0, cols),
 *     out[r * cols + c] == a[r * cols + c] + b[r * cols + c]
 * 
 * Error Conditions:
 * - Returns -1 if a, b, or out are NULL.
 * - Returns -1 if rows <= 0 or cols <= 0.
 * 
 * Side Effects:
 * - Writes results into out.
 * 
 * Complexity:
 * - Time: O(rows * cols).
 */
int matrixAdd (float* a, float* b, int rows, int cols, float* out) {
    if ((a == NULL || b == NULL || out == NULL) || (rows <= 0 || cols <= 0)) {
        return -1;
    }

    int size = rows * cols;

    for (int i = 0; i < size; i++) {
        out[i] = a[i] + b[i];
    }

    return 0;
}


/**
 * Element-wise subtraction of two matrices: out = a - b.
 * 
 * Parameters:
 * - a: input matrix in row-major order (length `rows * cols`).
 * - b: input matrix in row-major order (length `rows * cols`).
 * - rows: number of rows.
 * - cols: number of columns.
 * - out: output matrix (length `rows * cols`) where result values will be stored.
 * 
 * Returns:
 * - 0 on success.
 * - -1 on error.
 * 
 * Preconditions: 
 * - a != NULL.
 * - b != NULL.
 * - out != NULL.
 * - rows > 0.
 * - cols > 0.
 * - a must contain at least `rows * cols` elements.
 * - b must contain at least `rows * cols` elements.
 * 
 * Postconditions:
 * - For all r in [0, rows) and c in [0, cols),
 *     out[r * cols + c] == a[r * cols + c] - b[r * cols + c]
 * 
 * Error Conditions:
 * - Returns -1 if a, b, or out are NULL.
 * - Returns -1 if rows <= 0 or cols <= 0.
 * 
 * Side Effects:
 * - Writes results into out.
 * 
 * Complexity:
 * - Time: O(rows * cols).
 */
int matrixSub (float* a, float* b, int rows, int cols, float* out) {
    if ((a == NULL || b == NULL || out == NULL) || (rows <= 0 || cols <= 0)) {
        return -1;
    }

    int size = rows * cols;

    for (int i = 0; i < size; i++) {
        out[i] = a[i] - b[i];
    }

    return 0;
}


int matrixMultiply (float* a, float* b, int rows, int cols, float* out) {

}


int transposeMatrix (float* a, int rows, int cols, float* out) {

}


int inverse_matrix (float* a, int n, float* out) {

}