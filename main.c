#include <stdio.h>
#include <stdlib.h>
#include "data.h"
#include "loss.h"
#include "metrics.h"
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

/**
 * Demo: train and test every model on data/students.csv.
 *
 * Columns: hours_studied, hours_slept, exam_score, passed
 */
enum { FEATURES = 2, SCORE_COL = 2, PASSED_COL = 3, COLS = 4, CLASSES = 2, CLUSTERS = 3 };

static void printRow(const char* name, const float* y_true, const float* y_pred, int size) {
    printf("  %-22s %8.3f %9.3f %7.3f %6.3f\n", name,
           accuracy_score(y_true, y_pred, size), precision_score(y_true, y_pred, size),
           recall_score(y_true, y_pred, size), f1_score(y_true, y_pred, size));
}

int main(int argc, char** argv) {
    const char* filename = argc > 1 ? argv[1] : "data/students.csv";

    float* data = NULL;
    float* train = NULL;
    float* test = NULL;
    int rows, cols, trainRows, testRows;
    int status = 1;

    if (load_csv(filename, 1, &data, &rows, &cols) != 0) {
        fprintf(stderr, "Could not load %s. Run this from the project folder, or pass the path to the file.\n", filename);
        return 1;
    }
    if (cols != COLS) {
        fprintf(stderr, "%s should have %d columns, but has %d.\n", filename, COLS, cols);
        free(data);
        return 1;
    }

    seed_random(42);
    shuffle_data(data, rows, cols);
    if (split_data(data, rows, cols, 0.8f, &train, &test, &trainRows, &testRows) != 0
        || trainRows == 0 || testRows == 0) {
        fprintf(stderr, "Could not split the data into train and test sets.\n");
        free(train);
        free(test);
        free(data);
        return 1;
    }
    printf("Loaded %d students: %d to train on, %d to test on\n\n", rows, trainRows, testRows);

    float* X_train = malloc((size_t)trainRows * FEATURES * sizeof(float));
    float* X_test = malloc((size_t)testRows * FEATURES * sizeof(float));
    float* y_train = malloc((size_t)trainRows * sizeof(float));
    float* y_test = malloc((size_t)testRows * sizeof(float));
    float* predictions = malloc((size_t)testRows * sizeof(float));
    float weights[FEATURES + 1];
    float means[FEATURES];
    float stdDevs[FEATURES];
    float centroids[CLUSTERS * FEATURES];
    float components[FEATURES * FEATURES];
    float variances[FEATURES];
    int hiddenSizes[] = {8};
    NaiveBayes bayes = {0};
    DecisionTree tree = {0};
    RandomForest forest = {0};
    NeuralNetwork network = {0};

    if (!X_train || !X_test || !y_train || !y_test || !predictions) {
        fprintf(stderr, "Out of memory.\n");
        goto cleanup;
    }

    copy_columns(train, trainRows, cols, 0, FEATURES, X_train);
    copy_columns(test, testRows, cols, 0, FEATURES, X_test);

    /* linear regression: predict the exam score */
    copy_columns(train, trainRows, cols, SCORE_COL, 1, y_train);
    copy_columns(test, testRows, cols, SCORE_COL, 1, y_test);
    if (train_linear_regression(X_train, y_train, trainRows, FEATURES, weights) != 0) {
        fprintf(stderr, "Linear regression failed.\n");
        goto cleanup;
    }
    predict_linear_regression(weights, X_test, testRows, FEATURES, predictions);
    printf("Linear regression (exam score)\n");
    printf("  score = %.2f + %.2f * hours_studied + %.2f * hours_slept\n", weights[0], weights[1], weights[2]);
    printf("  mean squared error %.2f\n\n", mean_squared_error(y_test, predictions, testRows));

    /* the classifiers: predict pass or fail, from normalized features */
    copy_columns(train, trainRows, cols, PASSED_COL, 1, y_train);
    copy_columns(test, testRows, cols, PASSED_COL, 1, y_test);
    column_stats(X_train, trainRows, FEATURES, means, stdDevs);
    normalize_columns(X_train, trainRows, FEATURES, means, stdDevs);
    normalize_columns(X_test, testRows, FEATURES, means, stdDevs);

    printf("Classifiers (pass or fail)\n");
    printf("  %-22s %8s %9s %7s %6s\n", "", "accuracy", "precision", "recall", "f1");

    if (train_logistic_regression(X_train, y_train, trainRows, FEATURES, 0.1f, 2000, weights) != 0) {
        fprintf(stderr, "logistic regression failed.\n");
        goto cleanup;
    }
    predict_logistic_regression(weights, X_test, testRows, FEATURES, 0, predictions);
    printRow("logistic regression", y_test, predictions, testRows);

    if (train_svm(X_train, y_train, trainRows, FEATURES, 1, 1000, weights) != 0) {
        fprintf(stderr, "support vector machine failed.\n");
        goto cleanup;
    }
    predict_svm(weights, X_test, testRows, FEATURES, 0, predictions);
    printRow("support vector machine", y_test, predictions, testRows);

    if (predict_knn(X_train, y_train, trainRows, X_test, testRows, FEATURES, 5, predictions) != 0) {
        fprintf(stderr, "k-nearest neighbors failed.\n");
        goto cleanup;
    }
    printRow("k-nearest neighbors", y_test, predictions, testRows);

    if (train_naive_bayes(X_train, y_train, trainRows, FEATURES, CLASSES, &bayes) != 0) {
        fprintf(stderr, "naive Bayes failed.\n");
        goto cleanup;
    }
    predict_naive_bayes(&bayes, X_test, testRows, 0, predictions);
    printRow("naive Bayes", y_test, predictions, testRows);

    if (train_decision_tree(X_train, y_train, trainRows, FEATURES, CLASSES, 4, &tree) != 0) {
        fprintf(stderr, "decision tree failed.\n");
        goto cleanup;
    }
    predict_decision_tree(&tree, X_test, testRows, predictions);
    printRow("decision tree", y_test, predictions, testRows);

    if (train_random_forest(X_train, y_train, trainRows, FEATURES, CLASSES, 100, 0, &forest) != 0) {
        fprintf(stderr, "random forest failed.\n");
        goto cleanup;
    }
    predict_random_forest(&forest, X_test, testRows, predictions);
    printRow("random forest", y_test, predictions, testRows);

    if (train_neural_network(X_train, y_train, trainRows, FEATURES, CLASSES, hiddenSizes, 1, 0.05f, 200, 16, &network) != 0) {
        fprintf(stderr, "neural network failed.\n");
        goto cleanup;
    }
    predict_neural_network(&network, X_test, testRows, 0, predictions);
    printRow("neural network", y_test, predictions, testRows);

    /* these two don't use the labels */
    if (train_kmeans(X_train, trainRows, FEATURES, CLUSTERS, 100, centroids) != 0) {
        fprintf(stderr, "k-means failed.\n");
        goto cleanup;
    }
    printf("\nk-means, %d groups of students\n", CLUSTERS);
    for (int c = 0; c < CLUSTERS; c++) {
        /* undo the normalization */
        printf("  about %.1f hours studied and %.1f hours slept\n",
               centroids[c * FEATURES] * stdDevs[0] + means[0],
               centroids[c * FEATURES + 1] * stdDevs[1] + means[1]);
    }

    if (train_pca(X_train, trainRows, FEATURES, FEATURES, means, components, variances) != 0) {
        fprintf(stderr, "PCA failed.\n");
        goto cleanup;
    }
    printf("\nPrincipal component analysis\n");
    printf("  the first component holds %.0f%% of the variance\n", 100 * variances[0] / (variances[0] + variances[1]));
    status = 0;

cleanup:
    free_naive_bayes(&bayes);
    free_decision_tree(&tree);
    free_random_forest(&forest);
    free_neural_network(&network);
    free(X_train);
    free(X_test);
    free(y_train);
    free(y_test);
    free(predictions);
    free(train);
    free(test);
    free(data);
    return status;
}
