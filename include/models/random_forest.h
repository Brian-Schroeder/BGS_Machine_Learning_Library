#ifndef RANDOM_FOREST_H
#define RANDOM_FOREST_H

#include "decision_tree.h"

/**
 * Random forest classifier: many decision trees that vote. Labels are whole
 * numbers from 0 to classes - 1.
 *
 * The functions return 0 on success and -1 on error.
 */
typedef struct {
  int classes;
  int treeCount;
  DecisionTree* trees;
} RandomForest;

/**
 * Train tree_count trees on X (m x n). max_depth limits each tree, or 0 for no
 * limit. Call seed_random() (utils.h) first for a repeatable forest.
 * Free the forest with free_random_forest().
 */
int train_random_forest(const float* X, const float* y, int m, int n, int classes, int tree_count, int max_depth, RandomForest* forest);

/**
 * Write one label per row of X_test into predictions (length m_test).
 */
int predict_random_forest(const RandomForest* forest, const float* X_test, int m_test, float* predictions);

/**
 * Free the forest's memory. Safe to call after a failed training run.
 */
void free_random_forest(RandomForest* forest);

#endif
