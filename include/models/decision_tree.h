#ifndef DECISION_TREE_H
#define DECISION_TREE_H

/**
 * Decision tree classifier. Labels are whole numbers from 0 to classes - 1.
 * The features don't need to be normalized.
 *
 * The functions return 0 on success and -1 on error.
 */
typedef struct {
  int feature;      /* feature to test, or -1 if this node is a leaf */
  float threshold;  /* go left if the feature is <= threshold, else right */
  int left;         /* index of the left child in the nodes array */
  int right;        /* index of the right child in the nodes array */
  float label;      /* most common label of the training samples that got here */
} TreeNode;

typedef struct {
  int features;
  int nodeCount;
  TreeNode* nodes;  /* nodes[0] is the root */
} DecisionTree;

/**
 * Train on X (m x n). max_depth is the most questions the tree may ask about a
 * sample, or 0 for no limit. Free the tree with free_decision_tree().
 */
int train_decision_tree(const float* X, const float* y, int m, int n, int classes, int max_depth, DecisionTree* tree);

/**
 * Write one label per row of X_test into predictions (length m_test).
 */
int predict_decision_tree(const DecisionTree* tree, const float* X_test, int m_test, float* predictions);

/**
 * Free the tree's memory. Safe to call after a failed training run.
 */
void free_decision_tree(DecisionTree* tree);

#endif
