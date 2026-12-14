/*
 * data.c
 *
 * Implementations for dataset utilities: loading CSV files into a
 * float matrix, shuffling rows, and splitting into train/test sets.
 */

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../include/data.h"
#include "../include/utils.h"

/*
 * Read the next line that isn't blank, of any length, without its line ending.
 *
 * Parameters:
 * - f: open file
 * - line: buffer that grows to fit. Start it at NULL; the caller frees it.
 * - capacity: size of the buffer. Start it at 0.
 *
 * Returns:
 * - 1 if a line was read, 0 at the end of the file.
 * - -1 on error, or if the line holds a 0 byte, which means it isn't plain text.
 */
static int read_line(FILE* f, char** line, size_t* capacity) {
	size_t length = 0;
	int ch;

	do {
		ch = fgetc(f);
		if (ch == '\0') return -1;

		/* leave room for this character and the '\0' */
		if (length + 2 > *capacity) {
			size_t newCapacity = *capacity == 0 ? 256 : *capacity * 2;
			char* bigger = (char*)realloc(*line, newCapacity);
			if (!bigger) return -1;
			*line = bigger;
			*capacity = newCapacity;
		}

		if (ch != '\n' && ch != EOF) {
			(*line)[length++] = (char)ch;
			continue;
		}

		(*line)[length] = '\0';
		if ((*line)[strspn(*line, " \t\r")] != '\0') return 1;
		length = 0; /* blank line: start again */
	} while (ch != EOF);

	return ferror(f) ? -1 : 0;
}

/*
 * Parse one line of comma-separated numbers into row, which has `cols` floats.
 *
 * Returns 0 on success, -1 if a value isn't a finite number or there are too many.
 */
static int parse_row(const char* line, float* row, int cols) {
	const char* p = line;
	int c = 0;

	while (1) {
		p += strspn(p, " \t\r");

		if (*p != ',' && *p != '\0') {
			char* end;
			if (c >= cols) return -1;
			row[c] = strtof(p, &end);
			if (end == p || !isfinite(row[c])) return -1;
			p = end + strspn(end, " \t\r");
		} else if (c < cols) {
			row[c] = 0.0f; /* empty value */
		}

		if (*p == '\0') break;
		if (*p != ',') return -1;
		p++;
		c++;
	}

	for (c = c + 1; c < cols; ++c) row[c] = 0.0f; /* short line */
	return 0;
}

/*
 * Load a CSV file of floats into a newly-allocated row-major matrix.
 *
 * Parameters:
 * - filename: path to CSV file. Each line is a row, values separated by ','.
 * - has_header: non-zero if the first line holds column names, to skip it
 * - data: out parameter; on success *data will point to rows * cols floats.
 *         The caller owns the memory and must free it with free(*data).
 * - rows: out parameter for number of rows read
 * - cols: out parameter for number of columns (determined from the first row)
 *
 * Returns:
 * - 0 on success.
 * - -1 if the file can't be read, has no rows, has a value that isn't a
 *   number (including "nan" and "inf") or is too large for a float, has a row
 *   with more values than the first, or memory runs out.
 *   *data is then NULL and *rows and *cols are 0.
 *
 * Notes / edge cases:
 * - Empty lines are ignored.
 * - Empty values, and values missing from the end of a line, are set to 0.0f.
 * - Quoted values are not supported.
 */
int load_csv(const char* filename, int has_header, float** data, int* rows, int* cols) {
	if (!data || !rows || !cols) return -1;
	*data = NULL;
	*rows = 0;
	*cols = 0;
	if (!filename) return -1;

	FILE* f = fopen(filename, "rb"); /* "r" stops at a Ctrl-Z character on Windows */
	if (!f) return -1;

	/* skip the invisible marker (byte order mark) Excel puts at the start */
	if (fgetc(f) != 0xEF || fgetc(f) != 0xBB || fgetc(f) != 0xBF) rewind(f);

	char* line = NULL;
	size_t lineCapacity = 0;
	float* mat = NULL;
	size_t rowCapacity = 0;
	int row_count = 0;
	int col_count = 0;

	int status = 1;
	if (has_header) status = read_line(f, &line, &lineCapacity);

	while (status == 1 && (status = read_line(f, &line, &lineCapacity)) == 1) {
		if (col_count == 0) {
			/* count commas + 1 */
			col_count = 1;
			for (char* q = line; *q; ++q) if (*q == ',') col_count++;
		}

		if ((size_t)row_count == rowCapacity) {
			size_t newCapacity = rowCapacity == 0 ? 64 : rowCapacity * 2;
			float* bigger = (float*)realloc(mat, newCapacity * col_count * sizeof(float));
			if (!bigger) {
				status = -1;
				break;
			}
			mat = bigger;
			rowCapacity = newCapacity;
		}

		if (parse_row(line, mat + (size_t)row_count * col_count, col_count) != 0) {
			status = -1;
			break;
		}
		row_count++;
	}

	free(line);
	fclose(f);

	if (status != 0 || row_count == 0) {
		free(mat);
		return -1;
	}

	*data = mat;
	*rows = row_count;
	*cols = col_count;
	return 0;
}


/*
 * Shuffle the rows of a row-major matrix in-place using Fisher-Yates.
 *
 * Parameters:
 * - data: matrix (rows x cols)
 * - rows: number of rows
 * - cols: number of columns
 *
 * Returns:
 * - 0 on success, -1 if data is NULL or a size is <= 0.
 *
 * Behaviour:
 * - Each row stays together, so features keep their label.
 * - Uses the library's random number generator. Call seed_random() first to
 *   get the same order every time.
 */
int shuffle_data(float* data, int rows, int cols) {
	if (!data || rows <= 0 || cols <= 0) return -1;

	for (int i = rows - 1; i > 0; --i) {
		int j = random_int(i + 1);
		if (i == j) continue;

		float* rowI = data + (size_t)i * cols;
		float* rowJ = data + (size_t)j * cols;
		for (int c = 0; c < cols; ++c) {
			float tmp = rowI[c];
			rowI[c] = rowJ[c];
			rowJ[c] = tmp;
		}
	}
	return 0;
}


/*
 * Split a dataset into train and test subsets according to trainRatio.
 *
 * Parameters:
 * - data: source matrix (rows x cols) in row-major order
 * - rows: number of rows in source
 * - cols: number of columns per row
 * - trainRatio: fraction (0..1) of rows to use for training (e.g. 0.8)
 * - xTrain: out param, pointer to newly-allocated matrix with trainRows rows
 * - xTest: out param, pointer to newly-allocated matrix with testRows rows
 * - trainRows: out param set to number of train rows
 * - testRows: out param set to number of test rows
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments or if memory runs out. Nothing is then allocated.
 *
 * Notes:
 * - The function copies rows into newly-allocated memory for both splits.
 * - The first rows go to train and the rest to test, so shuffle first.
 * - Caller is responsible for freeing both matrices with free().
 * - If trainRatio <= 0 -> all rows go to test. If >= 1 -> all rows go to train.
 *   The empty side is NULL with 0 rows.
 */
int split_data(const float* data, int rows, int cols, float trainRatio, float** xTrain, float** xTest, int* trainRows, int* testRows) {
	if (!xTrain || !xTest || !trainRows || !testRows) return -1;
	*xTrain = NULL;
	*xTest = NULL;
	*trainRows = 0;
	*testRows = 0;
	if (!data || rows <= 0 || cols <= 0) return -1;

	/* written as !(x > 0) so that a NaN is handled too */
	if (!(trainRatio > 0.0f)) trainRatio = 0.0f;
	if (trainRatio > 1.0f) trainRatio = 1.0f;

	/* 0.84f is really 0.8399999738, so without the nudge 84% of 2425 rows would
	   be 2036 instead of 2037 */
	int tRows = (int)((double)rows * trainRatio * (1.0 + FLT_EPSILON));
	if (tRows > rows) tRows = rows;
	int sRows = rows - tRows;

	size_t rowBytes = (size_t)cols * sizeof(float);
	float* train = NULL;
	float* test = NULL;
	if (tRows > 0) train = (float*)malloc(tRows * rowBytes);
	if (sRows > 0) test = (float*)malloc(sRows * rowBytes);
	if ((tRows > 0 && !train) || (sRows > 0 && !test)) {
		free(train);
		free(test);
		return -1;
	}

	if (train) memcpy(train, data, tRows * rowBytes);
	if (test) memcpy(test, data + (size_t)tRows * cols, sRows * rowBytes);

	*xTrain = train;
	*xTest = test;
	*trainRows = tRows;
	*testRows = sRows;
	return 0;
}


/*
 * Copy some neighbouring columns of a matrix into another matrix.
 *
 * Parameters:
 * - data: source matrix (rows x cols) in row-major order
 * - rows: number of rows
 * - cols: number of columns in the source
 * - firstCol: index of the first column to copy
 * - count: number of columns to copy
 * - out: output matrix (rows x count)
 *
 * Returns:
 * - 0 on success, -1 on invalid arguments or if the columns are out of range.
 */
int copy_columns(const float* data, int rows, int cols, int firstCol, int count, float* out) {
	if (!data || !out || rows <= 0 || cols <= 0) return -1;
	if (firstCol < 0 || count <= 0 || count > cols - firstCol) return -1;

	for (int r = 0; r < rows; ++r) {
		for (int c = 0; c < count; ++c) {
			out[(size_t)r * count + c] = data[(size_t)r * cols + firstCol + c];
		}
	}
	return 0;
}
