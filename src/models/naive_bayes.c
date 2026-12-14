#include <math.h>
#include <stdlib.h>
#include "../../include/models/naive_bayes.h"
#include "model_utils.h"

/**
 * Added to every variance, as a fraction of the largest feature variance, so a
 * feature that never changes within a class can't cause a division by zero.
 */
#define VARIANCE_SMOOTHING 1e-9

#define LOG_2_PI 1.8378770664093453

/**
 * Train a Gaussian naive Bayes classifier.
 *
 * Assumes that within a class every feature follows a normal distribution and
 * that the features are independent of each other. The second part is rarely
 * true, which is why it is called naive, but it often works well anyway.
 *
 * Parameters:
 * - X: feature matrix in row-major order (m x n)
 * - y: labels, whole numbers from 0 to classes - 1 (length m)
 * - m: number of samples
 * - n: number of features
 * - classes: number of classes
 * - model: where to store the trained model
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if X contains NAN or infinity, or if memory runs
 *   out. The model is then empty.
 *
 * Notes:
 * - A class with no training samples is never predicted.
 *
 * Complexity:
 * - Time: O(m * n).
 */
int train_naive_bayes(const float* X, const float* y, int m, int n, int classes, NaiveBayes* model) {
    if (model == NULL) {
        return -1;
    }
    *model = (NaiveBayes){0};
    if (X == NULL || y == NULL || m <= 0 || n <= 0 || classes <= 0) {
        return -1;
    }
    if (!all_finite(X, (size_t)m * n) || !valid_labels(y, m, classes)) {
        return -1;
    }

    size_t size = (size_t)classes * n;
    model->classes = classes;
    model->features = n;
    model->logPriors = calloc(classes, sizeof(double));
    model->means = calloc(size, sizeof(double));
    model->variances = calloc(size, sizeof(double));
    int* counts = calloc(classes, sizeof(int));
    if (model->logPriors == NULL || model->means == NULL || model->variances == NULL || counts == NULL) {
        free(counts);
        free_naive_bayes(model);
        return -1;
    }

    /* mean of each feature within each class */
    for (int i = 0; i < m; i++) {
        int label = (int)y[i];
        counts[label]++;
        for (int j = 0; j < n; j++) {
            model->means[(size_t)label * n + j] += X[(size_t)i * n + j];
        }
    }
    for (int c = 0; c < classes; c++) {
        for (int j = 0; j < n && counts[c] > 0; j++) {
            model->means[(size_t)c * n + j] /= counts[c];
        }
    }

    /* variance of each feature within each class */
    for (int i = 0; i < m; i++) {
        size_t offset = (size_t)y[i] * n;
        for (int j = 0; j < n; j++) {
            double diff = X[(size_t)i * n + j] - model->means[offset + j];
            model->variances[offset + j] += diff * diff;
        }
    }

    /* the largest variance of a feature over all the samples */
    double largest = 0.0;
    for (int j = 0; j < n; j++) {
        double mean = 0.0;
        double sumSquaredDiff = 0.0;
        for (int i = 0; i < m; i++) {
            mean += X[(size_t)i * n + j];
        }
        mean /= m;
        for (int i = 0; i < m; i++) {
            double diff = X[(size_t)i * n + j] - mean;
            sumSquaredDiff += diff * diff;
        }
        largest = fmax(largest, sumSquaredDiff / m);
    }
    double smoothing = VARIANCE_SMOOTHING * (largest > 0.0 ? largest : 1.0);

    for (int c = 0; c < classes; c++) {
        model->logPriors[c] = counts[c] > 0 ? log((double)counts[c] / m) : -INFINITY;
        for (int j = 0; j < n; j++) {
            double* variance = &model->variances[(size_t)c * n + j];
            *variance = (counts[c] > 0 ? *variance / counts[c] : 0.0) + smoothing;
        }
    }

    free(counts);
    return 0;
}

/**
 * Predict using a trained naive Bayes classifier.
 *
 * Parameters:
 * - model: trained model
 * - X_test: feature matrix for prediction (m_test x features)
 * - m_test: number of test samples
 * - return_prob: if non-zero, return probabilities instead of class labels
 * - predictions: output array, of length m_test for labels or
 *   m_test * classes for probabilities
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if X_test contains NAN or infinity, or if memory
 *   runs out.
 *
 * Complexity:
 * - Time: O(m_test * features * classes).
 */
int predict_naive_bayes(const NaiveBayes* model, const float* X_test, int m_test, int return_prob, float* predictions) {
    if (model == NULL || model->means == NULL || X_test == NULL || predictions == NULL || m_test <= 0) {
        return -1;
    }
    int n = model->features;
    int classes = model->classes;
    if (!all_finite(X_test, (size_t)m_test * n)) {
        return -1;
    }

    double* scores = malloc((size_t)classes * sizeof(double));
    if (scores == NULL) {
        return -1;
    }

    for (int i = 0; i < m_test; i++) {
        const float* row = X_test + (size_t)i * n;
        int best = -1;

        /* score = log(prior * density of every feature). Adding logs instead of
           multiplying keeps tiny densities from rounding to 0. */
        for (int c = 0; c < classes; c++) {
            const double* means = model->means + (size_t)c * n;
            const double* variances = model->variances + (size_t)c * n;
            scores[c] = model->logPriors[c];
            if (scores[c] == -INFINITY) {
                continue; /* never seen in training */
            }
            for (int j = 0; j < n; j++) {
                double diff = row[j] - means[j];
                scores[c] -= 0.5 * (LOG_2_PI + log(variances[j]) + diff * diff / variances[j]);
            }
            if (best == -1 || scores[c] > scores[best]) {
                best = c;
            }
        }

        if (!return_prob) {
            predictions[i] = (float)best;
            continue;
        }

        /* subtracting the best score first keeps exp() from rounding them all to 0 */
        double top = scores[best];
        double sum = 0.0;
        for (int c = 0; c < classes; c++) {
            scores[c] = exp(scores[c] - top);
            sum += scores[c];
        }
        for (int c = 0; c < classes; c++) {
            predictions[(size_t)i * classes + c] = (float)(scores[c] / sum);
        }
    }

    free(scores);
    return 0;
}

void free_naive_bayes(NaiveBayes* model) {
    if (model == NULL) {
        return;
    }
    free(model->logPriors);
    free(model->means);
    free(model->variances);
    *model = (NaiveBayes){0};
}
