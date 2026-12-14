#include <math.h>
#include <stdlib.h>
#include "../../include/models/kNearestNeighbors.h"
#include "model_utils.h"

typedef struct {
    double distance;
    float label;
} Neighbor;

/**
 * The most common label among the neighbors, which are sorted nearest first.
 * A tie goes to the label whose closest neighbor is nearest.
 */
static float majorityLabel(const Neighbor* neighbors, int k) {
    float best = neighbors[0].label;
    int bestVotes = 0;
    for (int i = 0; i < k; i++) {
        int votes = 0;
        for (int j = 0; j < k; j++) {
            if (neighbors[j].label == neighbors[i].label) {
                votes++;
            }
        }
        if (votes > bestVotes) {
            bestVotes = votes;
            best = neighbors[i].label;
        }
    }
    return best;
}

/**
 * Compute Euclidean distance between two vectors.
 *
 * Parameters:
 * - a: pointer to first vector
 * - b: pointer to second vector
 * - size: number of dimensions
 *
 * Returns:
 * - distance as a float.
 * - NAN if a pointer is NULL or size <= 0.
 */
float euclidean_distance(const float* a, const float* b, int size) {
    if (a == NULL || b == NULL || size <= 0) {
        return NAN;
    }
    return (float)sqrt(squared_distance(a, b, size));
}

/**
 * Predict labels using k-Nearest Neighbors.
 *
 * There is no training step: the model is the training set itself.
 *
 * Parameters:
 * - X_train: training features in row-major order (m_train x n)
 * - y_train: training labels (length m_train). Any number of classes.
 * - m_train: number of training samples
 * - X_test: test samples (m_test x n)
 * - m_test: number of test samples
 * - n: number of features
 * - k: number of neighbors. An odd k avoids ties between two classes.
 * - predictions: output array of length m_test
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if k > m_train, if a feature is NAN, or if memory
 *   runs out.
 *
 * Notes:
 * - Normalize the features first, or the one with the largest values will
 *   decide the distance on its own.
 *
 * Complexity:
 * - Time: O(m_test * m_train * (n + k)).
 */
int predict_knn(const float* X_train, const float* y_train, int m_train, const float* X_test, int m_test, int n, int k, float* predictions) {
    if (X_train == NULL || y_train == NULL || X_test == NULL || predictions == NULL) {
        return -1;
    }
    if (m_train <= 0 || m_test <= 0 || n <= 0 || k <= 0 || k > m_train) {
        return -1;
    }

    /* the k nearest found so far, sorted nearest first */
    Neighbor* nearest = malloc((size_t)k * sizeof(Neighbor));
    if (nearest == NULL) {
        return -1;
    }

    for (int t = 0; t < m_test; t++) {
        const float* sample = X_test + (size_t)t * n;
        int found = 0;

        for (int i = 0; i < m_train; i++) {
            double distance = squared_distance(sample, X_train + (size_t)i * n, n);
            if (isnan(distance)) {
                free(nearest);
                return -1;
            }
            if (found == k && distance >= nearest[k - 1].distance) {
                continue;
            }

            /* insert in order, dropping the furthest if there are already k */
            int slot = found < k ? found++ : k - 1;
            while (slot > 0 && nearest[slot - 1].distance > distance) {
                nearest[slot] = nearest[slot - 1];
                slot--;
            }
            nearest[slot].distance = distance;
            nearest[slot].label = y_train[i];
        }

        predictions[t] = majorityLabel(nearest, k);
    }

    free(nearest);
    return 0;
}
