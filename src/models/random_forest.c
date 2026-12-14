#include <math.h>
#include <stdlib.h>
#include "../../include/utils.h"
#include "../../include/models/random_forest.h"
#include "grow_tree.h"
#include "model_utils.h"

/**
 * Train a random forest classifier.
 *
 * One deep tree memorizes the noise in its training data. A forest grows many
 * that make different mistakes, so the mistakes are mostly outvoted. The trees
 * differ because each one:
 * - trains on m samples drawn at random with repeats
 * - only considers sqrt(n) randomly chosen features at each split
 *
 * Parameters:
 * - X: feature matrix in row-major order (m x n)
 * - y: labels, whole numbers from 0 to classes - 1 (length m)
 * - m: number of samples
 * - n: number of features
 * - classes: number of classes
 * - tree_count: number of trees, e.g. 100. More trees give steadier results but
 *   take longer.
 * - max_depth: limit on the depth of each tree, or 0 for no limit
 * - forest: where to store the trained forest
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if X contains NAN or infinity, or if memory runs
 *   out. The forest is then empty.
 *
 * Complexity:
 * - Time: O(tree_count * depth * sqrt(n) * m * log(m)).
 */
int train_random_forest(const float* X, const float* y, int m, int n, int classes, int tree_count, int max_depth, RandomForest* forest) {
    if (forest == NULL) {
        return -1;
    }
    *forest = (RandomForest){0};
    if (X == NULL || y == NULL || m <= 0 || n <= 0 || classes <= 0 || tree_count <= 0 || max_depth < 0) {
        return -1;
    }
    if (!all_finite(X, (size_t)m * n) || !valid_labels(y, m, classes)) {
        return -1;
    }

    int* samples = malloc((size_t)m * sizeof(int));
    forest->trees = calloc(tree_count, sizeof(DecisionTree));
    if (samples == NULL || forest->trees == NULL) {
        free(samples);
        free_random_forest(forest);
        return -1;
    }
    forest->classes = classes;
    forest->treeCount = tree_count;

    int featuresPerSplit = (int)sqrt(n);
    for (int t = 0; t < tree_count; t++) {
        for (int i = 0; i < m; i++) {
            samples[i] = random_int(m);
        }
        if (grow_tree(X, y, n, classes, max_depth, samples, m, featuresPerSplit, &forest->trees[t]) != 0) {
            free(samples);
            free_random_forest(forest);
            return -1;
        }
    }

    free(samples);
    return 0;
}

/**
 * Predict using a trained random forest. Every tree gets one vote, and a tie
 * goes to the lowest label.
 *
 * Parameters:
 * - forest: trained forest
 * - X_test: feature matrix for prediction (m_test x features)
 * - m_test: number of test samples
 * - predictions: output array of length m_test
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if X_test contains NAN or infinity, or if memory
 *   runs out.
 */
int predict_random_forest(const RandomForest* forest, const float* X_test, int m_test, float* predictions) {
    if (forest == NULL || forest->trees == NULL || X_test == NULL || predictions == NULL || m_test <= 0) {
        return -1;
    }
    int n = forest->trees[0].features;
    if (!all_finite(X_test, (size_t)m_test * n)) {
        return -1;
    }

    int* votes = malloc((size_t)forest->classes * sizeof(int));
    if (votes == NULL) {
        return -1;
    }

    for (int i = 0; i < m_test; i++) {
        for (int c = 0; c < forest->classes; c++) {
            votes[c] = 0;
        }
        for (int t = 0; t < forest->treeCount; t++) {
            votes[(int)tree_label(&forest->trees[t], X_test + (size_t)i * n)]++;
        }
        int winner = 0;
        for (int c = 1; c < forest->classes; c++) {
            if (votes[c] > votes[winner]) {
                winner = c;
            }
        }
        predictions[i] = (float)winner;
    }

    free(votes);
    return 0;
}

void free_random_forest(RandomForest* forest) {
    if (forest == NULL) {
        return;
    }
    for (int t = 0; t < forest->treeCount; t++) {
        free_decision_tree(&forest->trees[t]);
    }
    free(forest->trees);
    *forest = (RandomForest){0};
}
