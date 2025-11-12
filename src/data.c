/*
 * data.c
 *
 * Implementations for dataset utilities: loading CSV files into a
 * float matrix, shuffling rows, and splitting into train/test sets.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../include/data.h"

/*
 * Load a CSV file of floats into a newly-allocated 2D array.
 *
 * Parameters:
 * - filename: path to CSV file. Each line is a row, values separated by ','.
 * - data: out parameter; on success *data will point to a float** (rows pointers
 *         each pointing to an array of `cols` floats). The caller owns the
 *         allocated memory and must free rows and each row separately.
 * - rows: out parameter for number of rows read
 * - cols: out parameter for number of columns (determined from first non-empty row)
 *
 * Notes / edge cases:
 * - Empty lines are ignored.
 * - Lines with fewer values than the first row will have the missing values set to 0.0f.
 * - This function does two passes over the file: one to count rows and determine
 *   column count, and a second to parse and allocate. It's simple and portable.
 */
void load_csv(const char* filename, float*** data, int* rows, int* cols) {
	FILE* f = fopen(filename, "r");
	if (!f) {
		*data = NULL;
		*rows = 0;
		*cols = 0;
		return;
	}

	char line[8192];
	int row_count = 0;
	int col_count = 0;

	/* First pass: determine number of rows and columns (from first non-empty line) */
	while (fgets(line, sizeof(line), f)) {
		/* skip empty / whitespace-only lines */
		char* p = line;
		while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
		if (*p == '\0') continue;

		row_count++;
		if (col_count == 0) {
			/* count commas + 1 */
			int cols_here = 1;
			for (char* q = line; *q; ++q) if (*q == ',') cols_here++;
			col_count = cols_here;
		}
	}

	if (row_count == 0 || col_count == 0) {
		fclose(f);
		*data = NULL;
		*rows = 0;
		*cols = 0;
		return;
	}

	/* allocate container */
	float** mat = (float**)malloc(sizeof(float*) * row_count);
	if (!mat) {
		fclose(f);
		*data = NULL;
		*rows = 0;
		*cols = 0;
		return;
	}
	for (int i = 0; i < row_count; ++i) {
		mat[i] = (float*)calloc(col_count, sizeof(float));
		if (!mat[i]) {
			/* clean up on allocation failure */
			for (int j = 0; j < i; ++j) free(mat[j]);
			free(mat);
			fclose(f);
			*data = NULL;
			*rows = 0;
			*cols = 0;
			return;
		}
	}

	/* Second pass: parse values */
	rewind(f);
	int r = 0;
	while (fgets(line, sizeof(line), f) && r < row_count) {
		/* skip empty lines */
		char* p = line;
		while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
		if (*p == '\0') continue;

		/* tokenize by comma */
		char* saveptr = NULL;
		char* tok = strtok_r(line, ",", &saveptr);
		int c = 0;
		while (tok && c < col_count) {
			/* trim leading spaces */
			while (*tok == ' ' || *tok == '\t') tok++;
			mat[r][c] = strtof(tok, NULL);
			++c;
			tok = strtok_r(NULL, ",", &saveptr);
		}
		/* remaining columns (if any) are left as 0.0f because we used calloc */
		r++;
	}

	fclose(f);

	*data = mat;
	*rows = row_count;
	*cols = col_count;
}


/*
 * Shuffle the rows of a float** matrix in-place using Fisher-Yates.
 *
 * Parameters:
 * - data: matrix as float** where each element is a pointer to a row of length `cols`.
 * - rows: number of rows
 * - cols: number of columns (not used for pointer swap but kept for symmetry)
 *
 * Behaviour:
 * - swaps row pointers, which is O(1) per swap.
 * - seeds the RNG on first use (calls srand(time(NULL))).
 */
void shuffle_data(float** data, int rows, int cols) {
	(void)cols; /* unused but kept for API compatibility */
	static int seeded = 0;
	if (!seeded) {
		srand((unsigned int)time(NULL));
		seeded = 1;
	}

	for (int i = rows - 1; i > 0; --i) {
		int j = rand() % (i + 1);
		if (i != j) {
			float* tmp = data[i];
			data[i] = data[j];
			data[j] = tmp;
		}
	}
}


/*
 * Split a dataset (float** data) into train and test subsets according to trainRatio.
 *
 * Parameters:
 * - data: source matrix (rows x cols)
 * - rows: number of rows in source
 * - cols: number of columns per row
 * - trainRatio: fraction (0..1) of rows to use for training (e.g. 0.8)
 * - xTrain: out param, pointer to newly-allocated float** with trainRows rows
 * - XTest: out param, pointer to newly-allocated float** with testRows rows
 * - trainRows: out param set to number of train rows
 * - testRows: out param set to number of test rows
 *
 * Notes:
 * - The function copies row contents into newly-allocated memory for both splits.
 * - Caller is responsible for freeing both returned matrices and their rows.
 * - If trainRatio <= 0 -> all rows go to test. If >= 1 -> all rows go to train.
 */
void split_data(float** data, int rows, int cols, float trainRatio, float*** xTrain, float*** XTest, int* trainRows, int* testRows) {
	if (rows <= 0 || cols <= 0) {
		*xTrain = NULL;
		*XTest = NULL;
		*trainRows = 0;
		*testRows = 0;
		return;
	}

	if (trainRatio <= 0.0f) trainRatio = 0.0f;
	if (trainRatio >= 1.0f) trainRatio = 1.0f;

	int tRows = (int)(rows * trainRatio);
	if (tRows < 0) tRows = 0;
	if (tRows > rows) tRows = rows;
	int sRows = rows - tRows;

	/* allocate train */
	float** train = NULL;
	float** test = NULL;
	if (tRows > 0) {
		train = (float**)malloc(sizeof(float*) * tRows);
		for (int i = 0; i < tRows; ++i) {
			train[i] = (float*)malloc(sizeof(float) * cols);
			for (int c = 0; c < cols; ++c) train[i][c] = data[i][c];
		}
	}

	if (sRows > 0) {
		test = (float**)malloc(sizeof(float*) * sRows);
		for (int i = 0; i < sRows; ++i) {
			test[i] = (float*)malloc(sizeof(float) * cols);
			for (int c = 0; c < cols; ++c) test[i][c] = data[tRows + i][c];
		}
	}

	*xTrain = train;
	*XTest = test;
	*trainRows = tRows;
	*testRows = sRows;
}
