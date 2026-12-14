#ifndef GROW_TREE_H
#define GROW_TREE_H

#include "../../include/models/decision_tree.h"

/**
 * Grow a decision tree from some of the rows of X. Shared by the decision tree
 * and the random forest. This header is internal to the library.
 *
 * Parameters:
 * - X, y, n, classes, max_depth: as for train_decision_tree(), already checked
 * - samples: indexes of the rows to use, which may repeat. Gets reordered.
 * - count: number of samples
 * - features_per_split: how many features to try at each node. Below n, they
 *   are picked at random.
 * - tree: where to store the tree
 *
 * Returns 0 on success, or -1 with an empty tree if memory runs out.
 */
int grow_tree(const float* X, const float* y, int n, int classes, int max_depth, int* samples, int count, int features_per_split, DecisionTree* tree);

/**
 * Label of one sample.
 */
float tree_label(const DecisionTree* tree, const float* row);

#endif
