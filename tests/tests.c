#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "data.h"
#include "linalg.h"
#include "loss.h"
#include "metrics.h"
#include "optimizer.h"
#include "stats.h"
#include "utils.h"
#include "models/decision_tree.h"
#include "models/kNearestNeighbors.h"
#include "models/kmeans.h"
#include "models/linear_regression.h"
#include "models/logistic_regression.h"
#include "models/naive_bayes.h"
#include "models/neural_network.h"
#include "models/pca.h"
#include "models/random_forest.h"
#include "models/svm.h"

static int checks = 0;
static int failures = 0;

#define CHECK(condition) check((condition), #condition, __LINE__)
#define CHECK_NEAR(actual, expected, tolerance) \
    checkNear((actual), (expected), (tolerance), #actual, __LINE__)

static void check(int passed, const char* text, int line) {
    checks++;
    if (!passed) {
        failures++;
        printf("FAILED line %d: %s\n", line, text);
    }
}

static void checkNear(double actual, double expected, double tolerance, const char* text, int line) {
    checks++;
    /* written as !(x <= y) so that a NaN fails */
    if (!(fabs(actual - expected) <= tolerance)) {
        failures++;
        printf("FAILED line %d: %s is %g, expected %g\n", line, text, actual, expected);
    }
}

static void test_vectors(void) {
    float a[] = {1, 2, 3};
    float b[] = {4, -5, 6};
    float out[3];
    float value;

    CHECK(dotProduct(a, b, 3, &value) == 0);
    CHECK_NEAR(value, 12, 1e-6);
    CHECK(vectorAdd(a, b, 3, out) == 0);
    CHECK(out[0] == 5 && out[1] == -3 && out[2] == 9);
    CHECK(vectorSub(a, b, 3, out) == 0);
    CHECK(out[0] == -3 && out[1] == 7 && out[2] == -3);
    CHECK(scalarMultiplyVector(2, a, 3, out) == 0);
    CHECK(out[0] == 2 && out[1] == 4 && out[2] == 6);

    float v[] = {3, 4};
    float zero[] = {0, 0};
    CHECK(vectorNorm(v, 2, &value) == 0);
    CHECK_NEAR(value, 5, 1e-6);
    CHECK(vectorScaleToUnit(v, 2, out) == 0);
    CHECK_NEAR(out[0], 0.6, 1e-6);
    CHECK_NEAR(out[1], 0.8, 1e-6);
    CHECK(vectorScaleToUnit(zero, 2, out) == -1);

    /* squaring these overflows a float, or rounds to 0 */
    float big[] = {3e20f, 4e20f};
    float tiny[] = {3e-25f, 4e-25f};
    CHECK(vectorNorm(big, 2, &value) == 0);
    CHECK_NEAR(value / 5e20, 1, 1e-6);
    CHECK(vectorNorm(tiny, 2, &value) == 0);
    CHECK_NEAR(value / 5e-25, 1, 1e-6);
    CHECK(vectorScaleToUnit(big, 2, out) == 0);
    CHECK_NEAR(out[0], 0.6, 1e-6);
    CHECK(vectorScaleToUnit(tiny, 2, out) == 0);
    CHECK_NEAR(out[1], 0.8, 1e-6);
    float infinite[] = {INFINITY, 1};
    CHECK(vectorScaleToUnit(infinite, 2, out) == -1);

    /* a float total gets stuck at 16777216, where adding 1 no longer changes it */
    float large[] = {16777216, 1, 1, 1, 1};
    float ones[] = {1, 1, 1, 1, 1};
    CHECK(dotProduct(large, ones, 5, &value) == 0);
    CHECK(value == 16777220);

    CHECK(dotProduct(NULL, b, 3, &value) == -1);
    CHECK(vectorAdd(a, b, 0, out) == -1);
}

static void test_matrices(void) {
    float a[] = {1, 2, 3,
                 4, 5, 6};
    float b[] = {7, 8,
                 9, 10,
                 11, 12};
    float out[9];

    CHECK(matrixAdd(a, a, 2, 3, out) == 0);
    CHECK(out[0] == 2 && out[5] == 12);
    CHECK(matrixSub(a, a, 2, 3, out) == 0);
    CHECK(out[0] == 0 && out[5] == 0);

    /* different shapes: (2 x 3) * (3 x 2) */
    float product[] = {58, 64, 139, 154};
    CHECK(matrixMultiply(a, b, 2, 3, 2, out) == 0);
    CHECK(memcmp(out, product, sizeof(product)) == 0);
    CHECK(matrixMultiply(a, b, 2, 3, 2, a) == -1);
    CHECK(matrixMultiply(a, b, 2, 0, 2, out) == -1);

    float transposed[] = {1, 4, 2, 5, 3, 6};
    CHECK(transposeMatrix(a, 2, 3, out) == 0);
    CHECK(memcmp(out, transposed, sizeof(transposed)) == 0);
    CHECK(transposeMatrix(a, 2, 3, a) == -1);
}

static void test_inverse(void) {
    float out[16];
    float a[] = {4, 7, 2, 6};
    CHECK(inverse_matrix(a, 2, out) == 0);
    CHECK_NEAR(out[0], 0.6, 1e-6);
    CHECK_NEAR(out[1], -0.7, 1e-6);
    CHECK_NEAR(out[2], -0.2, 1e-6);
    CHECK_NEAR(out[3], 0.4, 1e-6);

    /* needs a row swap, because the first pivot is 0 */
    float swap[] = {0, 1, 1, 0};
    CHECK(inverse_matrix(swap, 2, out) == 0);
    CHECK(memcmp(out, swap, sizeof(swap)) == 0);

    /* very different scales, but not singular */
    float scales[] = {1e-10f, 0, 0, 1e10f};
    CHECK(inverse_matrix(scales, 2, out) == 0);
    CHECK_NEAR(out[0] / 1e10, 1, 1e-6);
    CHECK_NEAR(out[3] * 1e10, 1, 1e-6);

    /* columns in very different units, but not singular */
    float units[] = {1, 1e-10f, 1, -1e-10f};
    CHECK(inverse_matrix(units, 2, out) == 0);
    CHECK_NEAR(out[0], 0.5, 1e-6);
    CHECK_NEAR(out[2] / 5e9, 1, 1e-6);
    CHECK_NEAR(out[3] / 5e9, -1, 1e-6);

    /* the inverse is 1e40, which doesn't fit in a float */
    float tiny[] = {1e-40f};
    CHECK(inverse_matrix(tiny, 1, out) == -1);

    float singular[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    float zeros[] = {0, 0, 0, 0};
    float notNumber[] = {NAN, 1, 1, 2};
    CHECK(inverse_matrix(singular, 3, out) == -1);
    CHECK(inverse_matrix(zeros, 2, out) == -1);
    CHECK(inverse_matrix(notNumber, 2, out) == -1);

    /* a * a^-1 should be the identity for random matrices of every size */
    seed_random(1);
    for (int n = 1; n <= 12; n++) {
        float random[144], inverse[144], product[144];
        for (int i = 0; i < n * n; i++) random[i] = random_float(-1, 1);
        for (int i = 0; i < n; i++) random[i * n + i] += 4;
        CHECK(inverse_matrix(random, n, inverse) == 0);
        matrixMultiply(random, inverse, n, n, n, product);
        double worst = 0;
        for (int i = 0; i < n * n; i++) {
            worst = fmax(worst, fabs(product[i] - (i % (n + 1) == 0)));
        }
        CHECK_NEAR(worst, 0, 1e-5);
    }
}

static void test_stats(void) {
    float data[] = {2, 4, 4, 4, 5, 5, 7, 9};
    float out[8];
    CHECK_NEAR(getMean(data, 8), 5, 1e-6);
    CHECK_NEAR(variance(data, 8), 4, 1e-6);
    CHECK_NEAR(standard_deviation(data, 8), sqrt(32.0 / 7.0), 1e-6);

    /* not a whole number: variance used to be cut to an int */
    float small[] = {1, 2};
    CHECK_NEAR(variance(small, 2), 0.25, 1e-6);

    CHECK(isnan(getMean(data, 0)));
    CHECK(isnan(variance(NULL, 8)));
    CHECK(isnan(standard_deviation(data, 1)));

    CHECK(min_max_normalize(data, 8, out) == 0);
    CHECK(out[0] == 0 && out[7] == 1);
    CHECK_NEAR(out[4], 3.0 / 7.0, 1e-6);

    CHECK(z_score_normalize(data, 8, out) == 0);
    CHECK_NEAR(getMean(out, 8), 0, 1e-6);
    CHECK_NEAR(standard_deviation(out, 8), 1, 1e-6);

    /* all the same value: no division by zero */
    float same[] = {0.1f, 0.1f, 0.1f};
    CHECK(min_max_normalize(same, 3, out) == 0);
    CHECK(out[0] == 0 && out[1] == 0 && out[2] == 0);
    CHECK(z_score_normalize(same, 3, out) == 0);
    CHECK(out[0] == 0 && out[1] == 0 && out[2] == 0);
    CHECK(z_score_normalize(same, 1, out) == 0);
    CHECK(out[0] == 0);

    float notNumber[] = {NAN, 1, 2};
    CHECK(min_max_normalize(notNumber, 3, out) == -1);

    float X[] = {1, 10, 7,
                 2, 20, 7,
                 3, 30, 7};
    float means[3], stdDevs[3];
    CHECK(column_stats(X, 3, 3, means, stdDevs) == 0);
    CHECK(means[0] == 2 && means[1] == 20 && means[2] == 7);
    CHECK(stdDevs[0] == 1 && stdDevs[1] == 10 && stdDevs[2] == 0);
    CHECK(normalize_columns(X, 3, 3, means, stdDevs) == 0);
    CHECK(X[0] == -1 && X[1] == -1 && X[2] == 0);
    CHECK(X[6] == 1 && X[7] == 1 && X[8] == 0);
}

static void test_utils(void) {
    CHECK_NEAR(sigmoid(0), 0.5, 1e-7);
    CHECK_NEAR(sigmoid(2), 0.880797, 1e-6);
    CHECK_NEAR(sigmoid(-2), 0.119203, 1e-6);
    CHECK(sigmoid(1000) == 1 && sigmoid(-1000) == 0);
    CHECK(relu(3) == 3 && relu(-3) == 0);
    CHECK_NEAR(tanh_activation(1), 0.761594, 1e-6);

    float arr[] = {-5, 3, 9, 9, 1};
    CHECK(argmax(arr, 5) == 2);
    CHECK(argmax(arr, 1) == 0);
    CHECK(argmax(arr, 0) == -1);
    CHECK(argmax(NULL, 3) == -1);

    float notNumber[] = {NAN, 1, 2, NAN};
    CHECK(argmax(notNumber, 4) == 2);

    seed_random(123);
    float first = random_float(0, 1);
    seed_random(123);
    CHECK(random_float(0, 1) == first);

    int outside = 0;
    double sum = 0;
    for (int i = 0; i < 100000; i++) {
        float x = random_float(-2, 4);
        if (x < -2 || x >= 4) outside++;
        sum += x;
        /* so narrow that rounding lands on max */
        float narrow = random_float(1, nextafterf(1, 2));
        if (narrow != 1) outside++;
    }
    CHECK(outside == 0);
    CHECK_NEAR(sum / 100000, 1, 0.05);

    int counts[5] = {0};
    for (int i = 0; i < 50000; i++) counts[random_int(5)]++;
    for (int i = 0; i < 5; i++) CHECK_NEAR(counts[i], 10000, 500);
    CHECK(random_int(0) == 0);
}

static void test_loss(void) {
    float y_true[] = {1, 2, 3};
    float y_pred[] = {1, 4, 2};
    CHECK_NEAR(mean_squared_error(y_true, y_pred, 3), 5.0 / 3.0, 1e-6);

    float oneHot[] = {0, 1, 0};
    float probabilities[] = {0.2f, 0.7f, 0.1f};
    CHECK_NEAR(cross_entropy_loss(oneHot, probabilities, 3), -log(0.7), 1e-6);

    float labels[] = {1, 0};
    float predicted[] = {0.9f, 0.2f};
    CHECK_NEAR(binary_cross_entropy_loss(labels, predicted, 2), -(log(0.9) + log(0.8)) / 2, 1e-6);

    /* completely wrong: large, but not infinite */
    float wrong[] = {0, 1};
    CHECK(isfinite(binary_cross_entropy_loss(labels, wrong, 2)));
    CHECK(binary_cross_entropy_loss(labels, wrong, 2) > 10);
    CHECK_NEAR(binary_cross_entropy_loss(labels, labels, 2), 0, 1e-6);

    float signs[] = {1, -1, 1};
    float scores[] = {2, 0.5f, 0.25f};
    CHECK_NEAR(hinge_loss(signs, scores, 3), (0 + 1.5 + 0.75) / 3, 1e-6);

    CHECK(isnan(mean_squared_error(y_true, y_pred, 0)));
    CHECK(isnan(hinge_loss(NULL, scores, 3)));
}

static void test_metrics(void) {
    /* TP = 3, FN = 1, FP = 2, TN = 4 */
    float y_true[] = {1, 1, 1, 1, 0, 0, 0, 0, 0, 0};
    float y_pred[] = {1, 1, 1, 0, 1, 1, 0, 0, 0, 0};
    int matrix[2][2];
    CHECK(confusion_matrix(y_true, y_pred, 10, matrix) == 0);
    CHECK(matrix[0][0] == 4 && matrix[0][1] == 2 && matrix[1][0] == 1 && matrix[1][1] == 3);
    CHECK_NEAR(accuracy_score(y_true, y_pred, 10), 0.7, 1e-6);
    CHECK_NEAR(precision_score(y_true, y_pred, 10), 0.6, 1e-6);
    CHECK_NEAR(recall_score(y_true, y_pred, 10), 0.75, 1e-6);
    CHECK_NEAR(f1_score(y_true, y_pred, 10), 2.0 / 3.0, 1e-6);

    float none[] = {0, 0};
    CHECK(precision_score(none, none, 2) == 0);
    CHECK(recall_score(none, none, 2) == 0);
    CHECK(f1_score(none, none, 2) == 0);
    CHECK(isnan(f1_score(none, none, 0)));
    CHECK(confusion_matrix(NULL, none, 2, matrix) == -1);
}

static int loadText(const char* text, int has_header, float** data, int* rows, int* cols) {
    const char* filename = "test_data.tmp.csv";
    FILE* f = fopen(filename, "wb");
    if (!f) return -2;
    fputs(text, f);
    fclose(f);
    int status = load_csv(filename, has_header, data, rows, cols);
    remove(filename);
    return status;
}

static void test_load_csv(void) {
    float* data;
    int rows, cols;

    /* blank lines, spaces, Windows line endings and no newline at the end */
    CHECK(loadText("1,2,3\r\n\r\n 4 , -5.5 ,6e1\n   \n7,8,9", 0, &data, &rows, &cols) == 0);
    CHECK(rows == 3 && cols == 3);
    if (data) CHECK(data[0] == 1 && data[4] == -5.5f && data[5] == 60 && data[8] == 9);
    free(data);

    /* header after Excel's byte order mark, then an empty value and a short row */
    CHECK(loadText("\xEF\xBB\xBF" "a,b,c\n1,,3\n4\n", 1, &data, &rows, &cols) == 0);
    CHECK(rows == 2 && cols == 3);
    if (data) CHECK(data[0] == 1 && data[1] == 0 && data[2] == 3 && data[3] == 4 && data[5] == 0);
    free(data);

    CHECK(loadText("\xEF\xBB\xBF" "1,2\n", 0, &data, &rows, &cols) == 0);
    if (data) CHECK(data[0] == 1);
    free(data);

    CHECK(loadText("a,b\n1,2\n", 0, &data, &rows, &cols) == -1); /* text */
    CHECK(data == NULL && rows == 0 && cols == 0);
    CHECK(loadText("1,2\n3,4x\n", 0, &data, &rows, &cols) == -1);
    CHECK(loadText("1,nan\n", 0, &data, &rows, &cols) == -1);
    CHECK(loadText("1,inf\n", 0, &data, &rows, &cols) == -1);
    CHECK(loadText("1,1e50\n", 0, &data, &rows, &cols) == -1);
    CHECK(loadText("1,2\n3,4\n\x1A\n5,6\n", 0, &data, &rows, &cols) == -1); /* Ctrl-Z */
    CHECK(loadText("1,2\n3,4,5\n", 0, &data, &rows, &cols) == -1);
    CHECK(loadText("", 0, &data, &rows, &cols) == -1);
    CHECK(loadText("a,b\n", 1, &data, &rows, &cols) == -1);
    CHECK(load_csv("no_such_file.csv", 0, &data, &rows, &cols) == -1);

    /* a line longer than 8192 characters, and enough rows to grow the buffer */
    enum { WIDE = 5000, TALL = 200 };
    char* text = malloc((size_t)WIDE * TALL * 2 + 1);
    CHECK(text != NULL);
    if (text) {
        char* p = text;
        for (int r = 0; r < TALL; r++) {
            for (int c = 0; c < WIDE; c++) {
                *p++ = (char)('0' + (r + c) % 10);
                *p++ = c == WIDE - 1 ? '\n' : ',';
            }
        }
        *p = '\0';
        CHECK(loadText(text, 0, &data, &rows, &cols) == 0);
        CHECK(rows == TALL && cols == WIDE);
        int wrong = 0;
        for (int i = 0; data && i < TALL * WIDE; i++) {
            if (data[i] != (float)((i / WIDE + i % WIDE) % 10)) wrong++;
        }
        CHECK(wrong == 0);
        free(data);
        free(text);
    }
}

static void test_shuffle_and_split(void) {
    enum { ROWS = 100 };
    float data[ROWS * 2];
    int seen[ROWS] = {0};
    for (int i = 0; i < ROWS; i++) {
        data[i * 2] = (float)i;
        data[i * 2 + 1] = (float)(i * 10);
    }

    seed_random(5);
    CHECK(shuffle_data(data, ROWS, 2) == 0);
    int moved = 0, broken = 0;
    for (int i = 0; i < ROWS; i++) {
        int row = (int)data[i * 2];
        seen[row]++;
        if (row != i) moved++;
        if (data[i * 2 + 1] != (float)(row * 10)) broken++;
    }
    for (int i = 0; i < ROWS; i++) if (seen[i] != 1) broken++;
    CHECK(moved > 50);
    CHECK(broken == 0);

    float *train, *test;
    int trainRows, testRows;
    CHECK(split_data(data, ROWS, 2, 0.8f, &train, &test, &trainRows, &testRows) == 0);
    CHECK(trainRows == 80 && testRows == 20);
    if (train && test) {
        CHECK(memcmp(train, data, 160 * sizeof(float)) == 0);
        CHECK(memcmp(test, data + 160, 40 * sizeof(float)) == 0);
    }
    free(train);
    free(test);

    CHECK(split_data(data, ROWS, 2, 1.5f, &train, &test, &trainRows, &testRows) == 0);
    CHECK(trainRows == ROWS && testRows == 0 && test == NULL);
    free(train);
    CHECK(split_data(data, ROWS, 2, -1, &train, &test, &trainRows, &testRows) == 0);
    CHECK(trainRows == 0 && testRows == ROWS && train == NULL);
    free(test);

    /* every whole percentage should give the exact number of rows */
    enum { MANY = 3000 };
    float* column = calloc(MANY, sizeof(float));
    CHECK(column != NULL);
    int wrong = 0;
    for (int size = 1; column && size <= MANY; size += 7) {
        for (int percent = 1; percent < 100; percent++) {
            split_data(column, size, 1, (float)(percent / 100.0), &train, &test, &trainRows, &testRows);
            if (trainRows != size * percent / 100 || trainRows + testRows != size) wrong++;
            free(train);
            free(test);
        }
    }
    CHECK(wrong == 0);
    free(column);

    float X[] = {1, 2, 3,
                 4, 5, 6};
    float out[4];
    CHECK(copy_columns(X, 2, 3, 1, 2, out) == 0);
    CHECK(out[0] == 2 && out[1] == 3 && out[2] == 5 && out[3] == 6);
    CHECK(copy_columns(X, 2, 3, 2, 2, out) == -1);
    CHECK(copy_columns(X, 2, 3, -1, 1, out) == -1);
}

static void test_optimizer(void) {
    /* y = 2 * x, with no intercept */
    float X[] = {1, 2, 3};
    float y[] = {2, 4, 6};
    float weights[] = {0};
    CHECK_NEAR(compute_cost(weights, X, y, 3, 1), 56.0 / 6.0, 1e-5);

    /* one step by hand: gradient = -(1*2 + 2*4 + 3*6) / 3 */
    CHECK(gradient_descent(weights, X, y, 3, 1, 0.1f, 1, NULL) == 0);
    CHECK_NEAR(weights[0], 0.1 * 28 / 3, 1e-6);

    CHECK(gradient_descent(weights, X, y, 3, 1, 0.1f, 200, NULL) == 0);
    CHECK_NEAR(weights[0], 2, 1e-5);
    CHECK_NEAR(compute_cost(weights, X, y, 3, 1), 0, 1e-8);

    /* learning rate too large */
    weights[0] = 0;
    CHECK(gradient_descent(weights, X, y, 3, 1, 10, 1000, NULL) == -1);
    CHECK(gradient_descent(weights, X, y, 3, 1, 0, 10, NULL) == -1);
    CHECK(gradient_descent(NULL, X, y, 3, 1, 0.1f, 10, NULL) == -1);
    CHECK(isnan(compute_cost(weights, X, y, 0, 1)));
}

static void test_linear_regression(void) {
    /* y = 3 + 2 * a - 0.5 * b, where b is a year and so far from 0 */
    enum { ROWS = 50 };
    float X[ROWS * 2], y[ROWS], predictions[ROWS];
    float weights[3], means[2], stdDevs[2];
    seed_random(9);
    for (int i = 0; i < ROWS; i++) {
        X[i * 2] = random_float(-5, 5);
        X[i * 2 + 1] = (float)(1990 + random_int(30));
        y[i] = 3 + 2 * X[i * 2] - 0.5f * X[i * 2 + 1];
    }

    CHECK(train_linear_regression(X, y, ROWS, 2, weights) == 0);
    CHECK_NEAR(weights[0], 3, 0.05);
    CHECK_NEAR(weights[1], 2, 1e-4);
    CHECK_NEAR(weights[2], -0.5, 1e-4);
    CHECK(predict_linear_regression(weights, X, ROWS, 2, predictions) == 0);
    CHECK_NEAR(mean_squared_error(y, predictions, ROWS), 0, 1e-5);

    /* gradient descent should find the same line */
    column_stats(X, ROWS, 2, means, stdDevs);
    normalize_columns(X, ROWS, 2, means, stdDevs);
    CHECK(train_linear_regression_gd(X, y, ROWS, 2, 0.1f, 2000, weights) == 0);
    CHECK_NEAR(weights[1] / stdDevs[0], 2, 1e-3);
    CHECK_NEAR(weights[2] / stdDevs[1], -0.5, 1e-3);
    CHECK(predict_linear_regression(weights, X, ROWS, 2, predictions) == 0);
    CHECK_NEAR(mean_squared_error(y, predictions, ROWS), 0, 1e-4);

    /* no single best answer */
    float constant[] = {1, 7, 2, 7, 3, 7, 4, 7};
    float target[] = {1, 2, 3, 5};
    CHECK(train_linear_regression(constant, target, 4, 2, weights) == -1);
    CHECK(train_linear_regression(constant, target, 2, 2, weights) == -1);

    float line[] = {1, 2, 3, 4};
    float badTarget[] = {1, NAN, 3, 4};
    float badFeature[] = {1, INFINITY, 3, 4};
    CHECK(train_linear_regression(line, target, 4, 1, weights) == 0);
    CHECK(train_linear_regression(line, badTarget, 4, 1, weights) == -1);
    CHECK(train_linear_regression(badFeature, target, 4, 1, weights) == -1);

    /* the second feature is a multiple of the first */
    int accepted = 0;
    for (int trial = 0; trial < 1000; trial++) {
        float factor = random_float(0.1f, 10);
        for (int i = 0; i < ROWS; i++) {
            X[i * 2] = random_float(-100, 100);
            X[i * 2 + 1] = X[i * 2] * factor;
        }
        if (train_linear_regression(X, y, ROWS, 2, weights) == 0) accepted++;
    }
    CHECK(accepted == 0);
}

static void test_logistic_regression(void) {
    float X[] = {-3, -2, -1, 1, 2, 3};
    float y[] = {0, 0, 0, 1, 1, 1};
    float weights[2], predictions[6];

    CHECK(train_logistic_regression(X, y, 6, 1, 0.5f, 500, weights) == 0);
    CHECK(predict_logistic_regression(weights, X, 6, 1, 0, predictions) == 0);
    CHECK(memcmp(predictions, y, sizeof(y)) == 0);
    CHECK(predict_logistic_regression(weights, X, 6, 1, 1, predictions) == 0);
    CHECK(predictions[0] > 0 && predictions[0] < 0.1f);
    CHECK(predictions[5] > 0.9f && predictions[5] < 1);

    /* overlapping classes have an exact answer: the probability at x = 0 is
       1/4 and at x = 1 is 3/4, so the weights are -log(3) and 2 * log(3) */
    float overlapX[] = {0, 0, 0, 0, 1, 1, 1, 1};
    float overlapY[] = {1, 0, 0, 0, 1, 1, 1, 0};
    CHECK(train_logistic_regression(overlapX, overlapY, 8, 1, 1, 5000, weights) == 0);
    CHECK_NEAR(weights[0], -log(3), 1e-4);
    CHECK_NEAR(weights[1], 2 * log(3), 1e-4);

    float notNumber[] = {NAN};
    CHECK(predict_logistic_regression(weights, notNumber, 1, 1, 0, predictions) == 0);
    CHECK(isnan(predictions[0]));

    float badLabels[] = {0, 0, 0, 1, 1, 2};
    CHECK(train_logistic_regression(X, badLabels, 6, 1, 0.5f, 10, weights) == -1);
    CHECK(train_logistic_regression(X, NULL, 6, 1, 0.5f, 10, weights) == -1);
}

static void test_knn(void) {
    float a[] = {0, 0}, b[] = {3, 4};
    CHECK_NEAR(euclidean_distance(a, b, 2), 5, 1e-6);
    CHECK(isnan(euclidean_distance(a, b, 0)));

    /* three clusters, labelled 0, 1 and 2 */
    float X_train[] = {0, 0, 0, 1, 1, 0,
                       10, 10, 10, 11, 11, 10,
                       -10, 10, -10, 11, -11, 10};
    float y_train[] = {0, 0, 0, 1, 1, 1, 2, 2, 2};
    float X_test[] = {0.5f, 0.5f, 9, 9, -9, 9};
    float predictions[3];
    CHECK(predict_knn(X_train, y_train, 9, X_test, 3, 2, 3, predictions) == 0);
    CHECK(predictions[0] == 0 && predictions[1] == 1 && predictions[2] == 2);

    /* the nearest point is outvoted at k = 3, and wins a tie at k = 2 */
    float line[] = {1, 2, 3, 50};
    float labels[] = {5, 6, 6, 5};
    float zero[] = {0};
    CHECK(predict_knn(line, labels, 4, zero, 1, 1, 1, predictions) == 0);
    CHECK(predictions[0] == 5);
    CHECK(predict_knn(line, labels, 4, zero, 1, 1, 2, predictions) == 0);
    CHECK(predictions[0] == 5);
    CHECK(predict_knn(line, labels, 4, zero, 1, 1, 3, predictions) == 0);
    CHECK(predictions[0] == 6);

    float notNumber[] = {1, NAN, 3, 50};
    CHECK(predict_knn(notNumber, labels, 4, zero, 1, 1, 1, predictions) == -1);
    CHECK(predict_knn(line, labels, 4, notNumber + 1, 1, 1, 1, predictions) == -1);

    CHECK(predict_knn(line, labels, 4, zero, 1, 1, 5, predictions) == -1);
    CHECK(predict_knn(line, labels, 4, zero, 1, 1, 0, predictions) == -1);
}

/* three round clusters of 2 features, centered far apart, labelled 0, 1 and 2 */
enum { BLOBS = 150 };

static void makeBlobs(float* X, float* y) {
    const float centers[3][2] = {{0, 0}, {10, 10}, {-10, 10}};
    for (int i = 0; i < BLOBS; i++) {
        y[i] = (float)(i % 3);
        for (int j = 0; j < 2; j++) {
            X[i * 2 + j] = centers[i % 3][j] + random_float(-2, 2);
        }
    }
}

static void test_naive_bayes(void) {
    float X[BLOBS * 2], y[BLOBS], predictions[BLOBS * 4];
    NaiveBayes model;
    seed_random(1);
    makeBlobs(X, y);
    CHECK(train_naive_bayes(X, y, BLOBS, 2, 3, &model) == 0);
    CHECK(predict_naive_bayes(&model, X, BLOBS, 0, predictions) == 0);
    CHECK(accuracy_score(y, predictions, BLOBS) == 1);
    free_naive_bayes(&model);

    /* by hand: class 0 has mean 1 and class 1 has mean 5, both with variance 1,
       so log(p1 / p0) at x = 4 is ((4 - 1)^2 - (4 - 5)^2) / 2 = 4 */
    float line[] = {0, 2, 4, 6};
    float labels[] = {0, 0, 1, 1};
    float point[] = {4};
    CHECK(train_naive_bayes(line, labels, 4, 1, 2, &model) == 0);
    CHECK(predict_naive_bayes(&model, point, 1, 1, predictions) == 0);
    CHECK_NEAR(predictions[0] + predictions[1], 1, 1e-6);
    CHECK_NEAR(log(predictions[1] / predictions[0]), 4, 1e-4);

    /* so far away that every density rounds to 0 */
    float far[] = {1e6f};
    CHECK(predict_naive_bayes(&model, far, 1, 1, predictions) == 0);
    CHECK(predictions[0] == 0 && predictions[1] == 1);
    float notNumber[] = {NAN};
    CHECK(predict_naive_bayes(&model, notNumber, 1, 0, predictions) == -1);
    free_naive_bayes(&model);

    /* class 0 has variance 1 and class 1 has variance 9. At x = 13 the squared
       distances are 169 and 9, so log(p1 / p0) = (169 - 9 / 9 - log(9)) / 2 */
    float spread[] = {-1, 1, 7, 13};
    float thirteen[] = {13};
    CHECK(train_naive_bayes(spread, labels, 4, 1, 2, &model) == 0);
    CHECK(predict_naive_bayes(&model, thirteen, 1, 1, predictions) == 0);
    CHECK_NEAR(log(predictions[0]) + (169 - 1 - log(9)) / 2, 0, 1e-3);
    free_naive_bayes(&model);

    /* class 1 of 4 is never seen, and the feature never changes */
    float same[] = {3, 3, 3, 3};
    float gap[] = {0, 2, 2, 3};
    CHECK(train_naive_bayes(same, gap, 4, 1, 4, &model) == 0);
    CHECK(predict_naive_bayes(&model, same, 1, 1, predictions) == 0);
    CHECK_NEAR(predictions[0], 0.25, 1e-6);
    CHECK(predictions[1] == 0);
    CHECK_NEAR(predictions[2], 0.5, 1e-6);
    free_naive_bayes(&model);

    float badLabels[][4] = {{0, 1, 2, 1}, {0, 1, -1, 1}, {0, 0.5f, 1, 1}, {0, NAN, 1, 1}};
    for (int i = 0; i < 4; i++) {
        CHECK(train_naive_bayes(line, badLabels[i], 4, 1, 2, &model) == -1);
    }
    CHECK(predict_naive_bayes(&model, line, 4, 0, predictions) == -1); /* not trained */
    free_naive_bayes(&model);
    free_naive_bayes(NULL);
}

static void test_svm(void) {
    /* the widest gap is between (0, 0) and (2, 2), so with a large C the line is
       (a + b) / 2 - 1 = 0. The intercept is penalized as well, which moves the
       exact answer: minimize w0^2 + 2 * w^2 with w0 = -1, w0 + 4 * w = 1 */
    float X[] = {0, 0, -1, 0, 0, -1, 2, 2, 3, 2, 2, 3};
    float y[] = {0, 0, 0, 1, 1, 1};
    float weights[3], predictions[6];
    seed_random(1);
    CHECK(train_svm(X, y, 6, 2, 1000, 10000, weights) == 0);
    CHECK_NEAR(weights[0], -1, 1e-3);
    CHECK_NEAR(weights[1], 0.5, 1e-3);
    CHECK_NEAR(weights[2], 0.5, 1e-3);
    CHECK(predict_svm(weights, X, 6, 2, 0, predictions) == 0);
    CHECK(memcmp(predictions, y, sizeof(y)) == 0);
    CHECK(predict_svm(weights, X, 6, 2, 1, predictions) == 0);
    CHECK_NEAR(predictions[0], -1, 1e-3);
    CHECK_NEAR(predictions[3], 1, 1e-3);

    /* a small C still works when one label is wrong */
    float noisyX[] = {-3, -2, -1, 1, 2, 3, 2.5f};
    float noisyY[] = {0, 0, 0, 1, 1, 1, 0};
    CHECK(train_svm(noisyX, noisyY, 7, 1, 1, 10000, weights) == 0);
    CHECK(predict_svm(weights, noisyX, 7, 1, 0, predictions) == 0 && predictions[0] == 0 && predictions[5] == 1);

    float signs[] = {-1, -1, -1, 1, 1, 1};
    CHECK(train_svm(X, signs, 6, 2, 1, 10, weights) == -1);
    CHECK(train_svm(X, y, 6, 2, 0, 10, weights) == -1);
    CHECK(predict_svm(NULL, X, 6, 2, 0, predictions) == -1);
}

static void test_decision_tree(void) {
    float X[BLOBS * 2], y[BLOBS], predictions[BLOBS];
    DecisionTree tree;

    /* one question is enough, halfway between 2 and 10 */
    float line[] = {1, 2, 10, 11};
    float labels[] = {0, 0, 1, 1};
    CHECK(train_decision_tree(line, labels, 4, 1, 2, 0, &tree) == 0);
    CHECK(tree.nodeCount == 3);
    if (tree.nodes) CHECK(tree.nodes[0].feature == 0 && tree.nodes[0].threshold == 6);
    free_decision_tree(&tree);

    /* XOR needs two levels, and the first one gains nothing on its own */
    float xorX[] = {0, 0, 0, 1, 1, 0, 1, 1};
    float xorY[] = {0, 1, 1, 0};
    CHECK(train_decision_tree(xorX, xorY, 4, 2, 2, 0, &tree) == 0);
    CHECK(predict_decision_tree(&tree, xorX, 4, predictions) == 0);
    CHECK(memcmp(predictions, xorY, sizeof(xorY)) == 0);
    free_decision_tree(&tree);

    /* random labels: no limit memorizes them all, depth 1 has only 3 nodes */
    seed_random(2);
    makeBlobs(X, y);
    for (int i = 0; i < BLOBS; i++) y[i] = (float)random_int(5);
    CHECK(train_decision_tree(X, y, BLOBS, 2, 5, 0, &tree) == 0);
    CHECK(predict_decision_tree(&tree, X, BLOBS, predictions) == 0);
    CHECK(accuracy_score(y, predictions, BLOBS) == 1);
    free_decision_tree(&tree);
    CHECK(train_decision_tree(X, y, BLOBS, 2, 5, 1, &tree) == 0);
    CHECK(tree.nodeCount == 3);
    free_decision_tree(&tree);

    /* identical samples with different labels can't be split: most common wins */
    float same[] = {7, 7, 7};
    float mixed[] = {1, 0, 1};
    CHECK(train_decision_tree(same, mixed, 3, 1, 2, 0, &tree) == 0);
    CHECK(tree.nodeCount == 1);
    CHECK(predict_decision_tree(&tree, same, 1, predictions) == 0 && predictions[0] == 1);
    free_decision_tree(&tree);

    /* neighbouring floats have no float in between, so halfway rounds down to
       the first of these pairs and up to the second */
    float close[] = {1, nextafterf(1, 2), nextafterf(nextafterf(1, 2), 2)};
    float two[] = {0, 1};
    for (int i = 0; i < 2; i++) {
        CHECK(train_decision_tree(close + i, two, 2, 1, 2, 0, &tree) == 0);
        CHECK(predict_decision_tree(&tree, close + i, 2, predictions) == 0);
        CHECK(predictions[0] == 0 && predictions[1] == 1);
        free_decision_tree(&tree);
    }

    CHECK(train_decision_tree(line, labels, 4, 1, 1, 0, &tree) == -1);
    CHECK(train_decision_tree(line, labels, 4, 1, 2, -1, &tree) == -1);
    CHECK(predict_decision_tree(&tree, line, 4, predictions) == -1); /* not trained */
    free_decision_tree(NULL);
}

static void test_random_forest(void) {
    float X[BLOBS * 2], y[BLOBS], predictions[BLOBS], again[BLOBS];
    RandomForest forest;
    seed_random(3);
    makeBlobs(X, y);
    CHECK(train_random_forest(X, y, BLOBS, 2, 3, 25, 0, &forest) == 0);
    CHECK(forest.treeCount == 25);

    /* new samples from the same clusters */
    float X_new[BLOBS * 2], y_new[BLOBS];
    makeBlobs(X_new, y_new);
    CHECK(predict_random_forest(&forest, X_new, BLOBS, predictions) == 0);
    CHECK(accuracy_score(y_new, predictions, BLOBS) == 1);
    free_random_forest(&forest);

    /* the same seed gives the same forest, even with meaningless labels */
    for (int i = 0; i < BLOBS; i++) y[i] = (float)random_int(3);
    seed_random(4);
    CHECK(train_random_forest(X, y, BLOBS, 2, 3, 5, 3, &forest) == 0);
    predict_random_forest(&forest, X_new, BLOBS, predictions);
    free_random_forest(&forest);
    seed_random(4);
    CHECK(train_random_forest(X, y, BLOBS, 2, 3, 5, 3, &forest) == 0);
    predict_random_forest(&forest, X_new, BLOBS, again);
    free_random_forest(&forest);
    CHECK(memcmp(predictions, again, sizeof(again)) == 0);

    CHECK(train_random_forest(X, y, BLOBS, 2, 3, 0, 0, &forest) == -1);
    CHECK(predict_random_forest(&forest, X, BLOBS, predictions) == -1); /* not trained */
    free_random_forest(NULL);
}

/* average cross-entropy loss of a network */
static double networkLoss(const NeuralNetwork* network, const float* X, const float* y, int m, int classes) {
    float probabilities[8 * 3];
    predict_neural_network(network, X, m, 1, probabilities);
    double sum = 0;
    for (int i = 0; i < m; i++) {
        float oneHot[3] = {0};
        oneHot[(int)y[i]] = 1;
        sum += cross_entropy_loss(oneHot, probabilities + i * classes, classes);
    }
    return sum / m;
}

static void test_neural_network(void) {
    /* Check backpropagation. One full-batch step with learning rate 1 moves each
       weight by minus its gradient, which should match the slope measured by
       nudging that weight. */
    enum { ROWS = 8, COLS = 2, CLASSES = 3 };
    float X[ROWS * COLS], y[ROWS];
    int hidden[] = {5, 4};
    NeuralNetwork before, after;
    seed_random(11);
    for (int i = 0; i < ROWS * COLS; i++) X[i] = random_float(-2, 2);
    for (int i = 0; i < ROWS; i++) y[i] = (float)(i % CLASSES);

    seed_random(12);
    CHECK(train_neural_network(X, y, ROWS, COLS, CLASSES, hidden, 2, 1, 0, ROWS, &before) == 0);
    seed_random(12);
    CHECK(train_neural_network(X, y, ROWS, COLS, CLASSES, hidden, 2, 1, 1, ROWS, &after) == 0);
    double worst = 0, largest = 0;
    for (int l = 0; before.weights && after.weights && l < before.layerCount; l++) {
        int count = before.sizes[l + 1] * (before.sizes[l] + 1);
        for (int i = 0; i < count; i++) {
            float original = before.weights[l][i];
            double gradient = (double)original - after.weights[l][i];
            before.weights[l][i] = original + 1e-3f;
            double up = networkLoss(&before, X, y, ROWS, CLASSES);
            before.weights[l][i] = original - 1e-3f;
            double down = networkLoss(&before, X, y, ROWS, CLASSES);
            before.weights[l][i] = original;
            worst = fmax(worst, fabs(gradient - (up - down) / 2e-3));
            largest = fmax(largest, fabs(gradient));
        }
    }
    CHECK_NEAR(worst, 0, 2e-3);
    CHECK(largest > 0.05);
    free_neural_network(&before);
    free_neural_network(&after);

    /* XOR can't be solved without a hidden layer */
    float xorX[] = {-1, -1, -1, 1, 1, -1, 1, 1};
    float xorY[] = {0, 1, 1, 0};
    float predictions[BLOBS];
    int eight[] = {8};
    CHECK(train_neural_network(xorX, xorY, 4, 2, 2, eight, 1, 0.1f, 2000, 4, &after) == 0);
    CHECK(predict_neural_network(&after, xorX, 4, 0, predictions) == 0);
    CHECK(memcmp(predictions, xorY, sizeof(xorY)) == 0);
    free_neural_network(&after);

    /* no hidden layers, and a last batch that is smaller than the others */
    float blobX[BLOBS * 2], blobY[BLOBS], means[2], stdDevs[2];
    makeBlobs(blobX, blobY);
    column_stats(blobX, BLOBS, 2, means, stdDevs);
    normalize_columns(blobX, BLOBS, 2, means, stdDevs);
    CHECK(train_neural_network(blobX, blobY, BLOBS, 2, 3, NULL, 0, 0.1f, 100, 16, &after) == 0);
    CHECK(predict_neural_network(&after, blobX, BLOBS, 0, predictions) == 0);
    CHECK(accuracy_score(blobY, predictions, BLOBS) == 1);
    free_neural_network(&after);

    int badSizes[] = {4, 0};
    CHECK(train_neural_network(xorX, xorY, 4, 2, 2, badSizes, 2, 0.1f, 10, 4, &after) == -1);
    CHECK(train_neural_network(xorX, xorY, 4, 2, 2, eight, 1, 1e38f, 100, 4, &after) == -1);
    CHECK(after.weights == NULL);
    CHECK(predict_neural_network(&after, xorX, 4, 0, predictions) == -1); /* not trained */
    free_neural_network(NULL);
}

static void test_kmeans(void) {
    float X[BLOBS * 2], y[BLOBS], centroids[BLOBS * 2], clusters[BLOBS];
    seed_random(6);
    makeBlobs(X, y);
    CHECK(train_kmeans(X, BLOBS, 2, 3, 100, centroids) == 0);
    CHECK(predict_kmeans(centroids, 3, X, BLOBS, 2, clusters) == 0);

    /* the cluster numbers are arbitrary, but must line up with the labels */
    int wrong = 0;
    for (int i = 0; i < BLOBS; i++) {
        if (clusters[i] != clusters[(int)y[i]]) wrong++;
    }
    CHECK(wrong == 0);
    CHECK(clusters[0] != clusters[1] && clusters[1] != clusters[2] && clusters[0] != clusters[2]);

    float line[] = {0, 2, 10, 12};
    CHECK(train_kmeans(line, 4, 1, 2, 100, centroids) == 0);
    CHECK_NEAR(fmin(centroids[0], centroids[1]), 1, 1e-6);
    CHECK_NEAR(fmax(centroids[0], centroids[1]), 11, 1e-6);
    CHECK_NEAR(kmeans_inertia(centroids, 2, line, 4, 1), 4, 1e-6);

    /* every sample its own cluster, then more clusters than different samples */
    CHECK(train_kmeans(X, BLOBS, 2, BLOBS, 100, centroids) == 0);
    CHECK_NEAR(kmeans_inertia(centroids, BLOBS, X, BLOBS, 2), 0, 1e-9);
    float repeated[] = {5, 5, 5, 8};
    CHECK(train_kmeans(repeated, 4, 1, 3, 100, centroids) == 0);
    CHECK_NEAR(kmeans_inertia(centroids, 3, repeated, 4, 1), 0, 1e-9);
    CHECK(isfinite(centroids[0]) && isfinite(centroids[1]) && isfinite(centroids[2]));

    CHECK(train_kmeans(line, 4, 1, 5, 100, centroids) == -1);
    CHECK(train_kmeans(line, 4, 1, 0, 100, centroids) == -1);
    CHECK(isnan(kmeans_inertia(NULL, 2, line, 4, 1)));
}

static void test_pca(void) {
    /* points on the line b = 2a, which has the direction (1, 2) / sqrt(5) */
    float line[] = {1, 2, 2, 4, 3, 6, 4, 8};
    float means[4], components[16], variances[4], positions[200], rebuilt[200];
    CHECK(train_pca(line, 4, 2, 2, means, components, variances) == 0);
    CHECK_NEAR(means[0], 2.5, 1e-6);
    CHECK_NEAR(means[1], 5, 1e-6);
    CHECK_NEAR(components[0], 1 / sqrt(5), 1e-6);
    CHECK_NEAR(components[1], 2 / sqrt(5), 1e-6);
    CHECK_NEAR(variances[0], 25.0 / 3.0, 1e-5);
    CHECK_NEAR(variances[1], 0, 1e-6);

    /* so one number per point is enough to rebuild it */
    CHECK(transform_pca(means, components, 1, line, 4, 2, positions) == 0);
    CHECK(inverse_transform_pca(means, components, 1, positions, 4, 2, rebuilt) == 0);
    for (int i = 0; i < 8; i++) CHECK_NEAR(rebuilt[i], line[i], 1e-5);

    /* all the components of random data: at right angles, sorted, and lossless */
    float X[200], product[16], transposed[16];
    seed_random(8);
    for (int i = 0; i < 200; i++) X[i] = random_float(-1, 1) * (float)(1 + i % 4);
    CHECK(train_pca(X, 50, 4, 4, means, components, variances) == 0);
    transposeMatrix(components, 4, 4, transposed);
    matrixMultiply(components, transposed, 4, 4, 4, product);
    for (int i = 0; i < 16; i++) CHECK_NEAR(product[i], i % 5 == 0, 1e-6);
    CHECK(variances[0] >= variances[1] && variances[1] >= variances[2] && variances[2] >= variances[3]);
    CHECK(transform_pca(means, components, 4, X, 50, 4, positions) == 0);
    CHECK(inverse_transform_pca(means, components, 4, positions, 50, 4, rebuilt) == 0);
    double worst = 0;
    for (int i = 0; i < 200; i++) worst = fmax(worst, fabs(rebuilt[i] - X[i]));
    CHECK_NEAR(worst, 0, 1e-5);

    float same[] = {3, 3, 3, 3};
    CHECK(train_pca(same, 2, 2, 2, means, components, variances) == 0);
    CHECK(variances[0] == 0 && variances[1] == 0);
    CHECK(train_pca(X, 1, 4, 2, means, components, variances) == -1);
    CHECK(train_pca(X, 50, 4, 5, means, components, variances) == -1);
    CHECK(transform_pca(means, components, 1, X, 50, 4, X) == -1);
}

int main(void) {
    test_vectors();
    test_matrices();
    test_inverse();
    test_stats();
    test_utils();
    test_loss();
    test_metrics();
    test_load_csv();
    test_shuffle_and_split();
    test_optimizer();
    test_linear_regression();
    test_logistic_regression();
    test_knn();
    test_naive_bayes();
    test_svm();
    test_decision_tree();
    test_random_forest();
    test_neural_network();
    test_kmeans();
    test_pca();

    printf("%d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
