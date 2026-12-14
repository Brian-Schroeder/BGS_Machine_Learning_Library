#include <float.h>
#include <math.h>
#include <stdlib.h>
#include "../include/linalg.h"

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
int dotProduct (const float* a, const float* b, int size, float* out) {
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
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum += (double)a[i] * b[i];
    }
    *out = (float)sum;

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
int vectorAdd (const float* a, const float* b, int size, float* out) {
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
int scalarMultiplyVector (float scalar, const float* v, int size, float* out) {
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
int vectorSub (const float* a, const float* b, int size, float* out) {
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
 * L2 norm of v as a double. Squaring a float above 1.8e19 overflows and
 * squaring one below 1e-23 rounds to 0, so the sum can't be done in float.
 */
static double norm (const float* v, int size) {
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum += (double)v[i] * v[i];
    }
    return sqrt(sum);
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
int vectorNorm (const float* v, int size, float* out) {
    if (v == NULL || out == NULL) {
        return -1;
    }
    if (size <= 0) {
        return -1;
    }

    *out = (float)norm(v, size);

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
 * - Returns -1 if v contains NAN or infinity.
 * 
 * Side Effects:
 * - Writes results into *out.
 * 
 * Complexity:
 * - Time: O(size).
 */
int vectorScaleToUnit (const float* v, int size, float* out) {
    if (v == NULL || out == NULL || size <= 0) {
        return -1;
    }

    double length = norm(v, size);

    /* check for 0 vector, avoid div by 0 */
    if (length == 0 || !isfinite(length)) {
        return -1;
    }
    /* scale to unit */
    for (int i = 0; i < size; i++) {
        out[i] = (float)(v[i] / length);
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
int matrixAdd (const float* a, const float* b, int rows, int cols, float* out) {
    if ((a == NULL || b == NULL || out == NULL) || (rows <= 0 || cols <= 0)) {
        return -1;
    }

    size_t size = (size_t)rows * cols;

    for (size_t i = 0; i < size; i++) {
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
int matrixSub (const float* a, const float* b, int rows, int cols, float* out) {
    if ((a == NULL || b == NULL || out == NULL) || (rows <= 0 || cols <= 0)) {
        return -1;
    }

    size_t size = (size_t)rows * cols;

    for (size_t i = 0; i < size; i++) {
        out[i] = a[i] - b[i];
    }

    return 0;
}


/**
 * Matrix product: out = a * b.
 * 
 * Parameters:
 * - a: input matrix in row-major order (length `rowsA * colsA`).
 * - b: input matrix in row-major order (length `colsA * colsB`).
 * - rowsA: number of rows in a.
 * - colsA: number of columns in a, which is also the number of rows in b.
 * - colsB: number of columns in b.
 * - out: output matrix (length `rowsA * colsB`) where result values will be stored.
 * 
 * Returns:
 * - 0 on success.
 * - -1 on error.
 * 
 * Preconditions: 
 * - a, b, and out are not NULL and hold at least the lengths given above.
 * - rowsA > 0, colsA > 0 and colsB > 0.
 * - out does not overlap a or b.
 * 
 * Postconditions:
 * - For all r in [0, rowsA) and c in [0, colsB),
 *     out[r * colsB + c] == sum_{k=0}^{colsA-1} a[r * colsA + k] * b[k * colsB + c]
 * 
 * Error Conditions:
 * - Returns -1 if a, b, or out are NULL.
 * - Returns -1 if rowsA <= 0, colsA <= 0 or colsB <= 0.
 * - Returns -1 if out is the same matrix as a or b.
 * 
 * Side Effects:
 * - Writes results into out.
 * 
 * Complexity:
 * - Time: O(rowsA * colsA * colsB).
 */
int matrixMultiply (const float* a, const float* b, int rowsA, int colsA, int colsB, float* out) {
    if ((a == NULL || b == NULL || out == NULL) || (rowsA <= 0 || colsA <= 0 || colsB <= 0)) {
        return -1;
    }
    if (out == a || out == b) {
        return -1;
    }

    for (int r = 0; r < rowsA; r++) {
        const float* rowA = a + (size_t)r * colsA;
        for (int c = 0; c < colsB; c++) {
            /* sum in double so rounding errors don't build up */
            double sum = 0.0;
            for (int k = 0; k < colsA; k++) {
                sum += (double)rowA[k] * b[(size_t)k * colsB + c];
            }
            out[(size_t)r * colsB + c] = (float)sum;
        }
    }

    return 0;
}


/**
 * Transpose a matrix: out = a^T.
 * 
 * Parameters:
 * - a: input matrix in row-major order (length `rows * cols`).
 * - rows: number of rows in a.
 * - cols: number of columns in a.
 * - out: output matrix (length `rows * cols`) with `cols` rows and `rows` columns.
 * 
 * Returns:
 * - 0 on success.
 * - -1 on error.
 * 
 * Preconditions: 
 * - a != NULL.
 * - out != NULL.
 * - rows > 0.
 * - cols > 0.
 * - out does not overlap a.
 * 
 * Postconditions:
 * - For all r in [0, rows) and c in [0, cols),
 *     out[c * rows + r] == a[r * cols + c]
 * 
 * Error Conditions:
 * - Returns -1 if a or out are NULL, or if they are the same matrix.
 * - Returns -1 if rows <= 0 or cols <= 0.
 * 
 * Side Effects:
 * - Writes results into out.
 * 
 * Complexity:
 * - Time: O(rows * cols).
 */
int transposeMatrix (const float* a, int rows, int cols, float* out) {
    if ((a == NULL || out == NULL || out == a) || (rows <= 0 || cols <= 0)) {
        return -1;
    }

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            out[(size_t)c * rows + r] = a[(size_t)r * cols + c];
        }
    }

    return 0;
}


/**
 * Invert a square matrix with Gauss-Jordan elimination: out = a^-1.
 * 
 * Puts a next to the identity matrix, [a | I], and applies row operations
 * until the left half is the identity. The right half is then a^-1.
 * 
 * Parameters:
 * - a: input matrix in row-major order (length `n * n`).
 * - n: number of rows and columns.
 * - out: output matrix (length `n * n`) where the inverse will be stored.
 * 
 * Returns:
 * - 0 on success.
 * - -1 on error.
 * 
 * Preconditions: 
 * - a != NULL.
 * - out != NULL.
 * - n > 0.
 * 
 * Postconditions:
 * - a * out is the identity matrix, up to rounding.
 * - On error, out is unchanged.
 * 
 * Error Conditions:
 * - Returns -1 if a or out are NULL, or if n <= 0.
 * - Returns -1 if a is singular, or too close to singular for float precision.
 * - Returns -1 if an element of the inverse is too large for a float.
 * - Returns -1 if memory runs out.
 * 
 * Side Effects:
 * - Writes results into out.
 * 
 * Complexity:
 * - Time: O(n^3).
 * - Memory: O(n^2).
 */
int inverse_matrix (const float* a, int n, float* out) {
    if (a == NULL || out == NULL || n <= 0) {
        return -1;
    }

    /* work holds [a | I], so each row has 2n elements. After it comes the
       largest element of each column, which needs n more. */
    size_t width = 2 * (size_t)n;
    double* work = calloc((size_t)n * width + n, sizeof(double));
    if (work == NULL) {
        return -1;
    }
    double* columnLargest = work + (size_t)n * width;

    for (int r = 0; r < n; r++) {
        double* row = work + r * width;
        double largest = 0.0;
        for (int c = 0; c < n; c++) {
            row[c] = a[(size_t)r * n + c];
            largest = fmax(largest, fabs(row[c]));
        }
        if (largest == 0.0) {
            /* a row of zeros: singular */
            free(work);
            return -1;
        }
        /* scale each row to a largest element of 1, so pivots are comparable */
        for (int c = 0; c < n; c++) {
            row[c] /= largest;
            columnLargest[c] = fmax(columnLargest[c], fabs(row[c]));
        }
        row[n + r] = 1.0 / largest;
    }

    for (int col = 0; col < n; col++) {
        /* use the row with the largest element in this column as the pivot row */
        int pivotRow = col;
        for (int r = col + 1; r < n; r++) {
            if (fabs(work[r * width + col]) > fabs(work[pivotRow * width + col])) {
                pivotRow = r;
            }
        }

        /* a pivot this small next to the column's original size is only rounding
           error. Written as !(x > y) so that a NaN is rejected too. */
        double smallestPivot = n * (double)FLT_EPSILON * columnLargest[col];
        if (!(fabs(work[pivotRow * width + col]) > smallestPivot)) {
            free(work);
            return -1;
        }

        if (pivotRow != col) {
            for (size_t c = 0; c < width; c++) {
                double tmp = work[col * width + c];
                work[col * width + c] = work[pivotRow * width + c];
                work[pivotRow * width + c] = tmp;
            }
        }

        /* make the pivot 1 */
        double pivot = work[col * width + col];
        for (size_t c = 0; c < width; c++) {
            work[col * width + c] /= pivot;
        }

        /* clear the rest of the column */
        for (int r = 0; r < n; r++) {
            double factor = work[r * width + col];
            if (r == col || factor == 0.0) {
                continue;
            }
            for (size_t c = 0; c < width; c++) {
                work[r * width + c] -= factor * work[col * width + c];
            }
        }
    }

    for (int r = 0; r < n; r++) {
        for (int c = 0; c < n; c++) {
            if (!(fabs(work[r * width + n + c]) <= FLT_MAX)) {
                free(work);
                return -1;
            }
        }
    }

    for (int r = 0; r < n; r++) {
        for (int c = 0; c < n; c++) {
            out[(size_t)r * n + c] = (float)work[r * width + n + c];
        }
    }

    free(work);
    return 0;
}
