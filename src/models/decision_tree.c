#include <stdlib.h>
#include "../../include/utils.h"
#include "grow_tree.h"
#include "model_utils.h"

/**
 * One feature of one sample, for sorting.
 */
typedef struct {
    float value;
    int label;
} Point;

/**
 * The samples belonging to a node are samples[start] to samples[end - 1].
 */
typedef struct {
    int start;
    int end;
    int depth;
} Range;

typedef struct {
    int feature; /* -1 if no split was found */
    float threshold;
    double score;
} Split;

static int comparePoints(const void* a, const void* b) {
    float x = ((const Point*)a)->value;
    float y = ((const Point*)b)->value;
    return (x > y) - (x < y);
}

/**
 * Find the best threshold for one feature, and store it in best if it beats the
 * split that is already there.
 *
 * A good split leaves each side with mostly one class. That is measured with
 * Gini impurity, 1 - sum(fraction of each class ^ 2). The split with the lowest
 * average impurity is the one with the highest
 *   sum(leftCounts^2) / leftSize + sum(rightCounts^2) / rightSize
 * and those sums are easy to update as samples move from right to left.
 */
static void tryFeature(Point* points, int count, int classes, const int* counts, int* leftCounts, int feature, Split* best) {
    double leftSquares = 0.0;
    double rightSquares = 0.0;
    for (int c = 0; c < classes; c++) {
        leftCounts[c] = 0;
        rightSquares += (double)counts[c] * counts[c];
    }

    qsort(points, count, sizeof(Point), comparePoints);

    for (int i = 0; i < count - 1; i++) {
        int label = points[i].label;
        /* (c + 1)^2 - c^2 = 2c + 1, and (c - 1)^2 - c^2 = -(2c - 1) */
        rightSquares -= 2.0 * (counts[label] - leftCounts[label]) - 1.0;
        leftSquares += 2.0 * leftCounts[label] + 1.0;
        leftCounts[label]++;

        float value = points[i].value;
        float next = points[i + 1].value;
        if (value == next) {
            continue; /* no threshold can separate equal values */
        }

        double score = leftSquares / (i + 1) + rightSquares / (count - i - 1);
        if (best->feature == -1 || score > best->score) {
            best->feature = feature;
            best->score = score;
            /* halfway between, unless rounding lands on the larger value */
            float middle = (float)(((double)value + next) / 2.0);
            best->threshold = middle < next ? middle : value;
        }
    }
}

int grow_tree(const float* X, const float* y, int n, int classes, int max_depth, int* samples, int count, int features_per_split, DecisionTree* tree) {
    /* every split adds 2 nodes, and there are at most `count` leaves */
    size_t maxNodes = 2 * (size_t)count - 1;
    TreeNode* nodes = malloc(maxNodes * sizeof(TreeNode));
    Range* ranges = malloc(maxNodes * sizeof(Range));
    Point* points = malloc((size_t)count * sizeof(Point));
    int* counts = malloc((size_t)classes * sizeof(int));
    int* leftCounts = malloc((size_t)classes * sizeof(int));
    int* features = malloc((size_t)n * sizeof(int));
    *tree = (DecisionTree){0};
    if (nodes == NULL || ranges == NULL || points == NULL || counts == NULL || leftCounts == NULL || features == NULL) {
        free(nodes);
        free(ranges);
        free(points);
        free(counts);
        free(leftCounts);
        free(features);
        return -1;
    }

    for (int j = 0; j < n; j++) {
        features[j] = j;
    }

    /* Nodes are added to the end of the array and split in order, so the array
       is also the list of work to do. Without recursion, a very deep tree can't
       overflow the stack. */
    int nodeCount = 1;
    ranges[0] = (Range){0, count, 0};

    for (int node = 0; node < nodeCount; node++) {
        Range range = ranges[node];
        int size = range.end - range.start;

        for (int c = 0; c < classes; c++) {
            counts[c] = 0;
        }
        for (int i = range.start; i < range.end; i++) {
            counts[(int)y[samples[i]]]++;
        }
        int common = 0;
        for (int c = 1; c < classes; c++) {
            if (counts[c] > counts[common]) {
                common = c;
            }
        }
        nodes[node] = (TreeNode){-1, 0.0f, -1, -1, (float)common};

        if (counts[common] == size || (max_depth > 0 && range.depth == max_depth)) {
            continue;
        }

        Split best = {-1, 0.0f, 0.0};
        int tried = 0;
        for (int f = 0; f < n && tried < features_per_split; f++) {
            if (features_per_split < n) {
                int swap = f + random_int(n - f);
                int picked = features[swap];
                features[swap] = features[f];
                features[f] = picked;
            }

            int varies = 0;
            for (int i = 0; i < size; i++) {
                int sample = samples[range.start + i];
                points[i].value = X[(size_t)sample * n + features[f]];
                points[i].label = (int)y[sample];
                varies |= points[i].value != points[0].value;
            }
            if (!varies) {
                continue; /* can't be split, so it doesn't count as tried */
            }
            tryFeature(points, size, classes, counts, leftCounts, features[f], &best);
            tried++;
        }
        if (best.feature == -1) {
            continue; /* every sample here has the same features */
        }

        /* move the samples that go left to the front */
        int middle = range.start;
        for (int i = range.start; i < range.end; i++) {
            int sample = samples[i];
            if (X[(size_t)sample * n + best.feature] <= best.threshold) {
                samples[i] = samples[middle];
                samples[middle] = sample;
                middle++;
            }
        }

        nodes[node].feature = best.feature;
        nodes[node].threshold = best.threshold;
        nodes[node].left = nodeCount;
        nodes[node].right = nodeCount + 1;
        ranges[nodeCount++] = (Range){range.start, middle, range.depth + 1};
        ranges[nodeCount++] = (Range){middle, range.end, range.depth + 1};
    }

    free(ranges);
    free(points);
    free(counts);
    free(leftCounts);
    free(features);

    /* give back the unused memory. If that fails the original is still valid. */
    TreeNode* smaller = realloc(nodes, (size_t)nodeCount * sizeof(TreeNode));
    tree->nodes = smaller != NULL ? smaller : nodes;
    tree->nodeCount = nodeCount;
    tree->features = n;
    return 0;
}

float tree_label(const DecisionTree* tree, const float* row) {
    const TreeNode* node = &tree->nodes[0];
    while (node->feature != -1) {
        node = &tree->nodes[row[node->feature] <= node->threshold ? node->left : node->right];
    }
    return node->label;
}

/**
 * Train a decision tree classifier.
 *
 * Starts with all the samples in one node, then keeps splitting nodes in two
 * with the question "is this feature <= this threshold?" that best separates
 * the classes.
 *
 * Parameters:
 * - X: feature matrix in row-major order (m x n)
 * - y: labels, whole numbers from 0 to classes - 1 (length m)
 * - m: number of samples
 * - n: number of features
 * - classes: number of classes
 * - max_depth: most questions to ask about a sample, or 0 for no limit. With no
 *   limit the tree memorizes the training set, noise included.
 * - tree: where to store the trained tree
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if X contains NAN or infinity, or if memory runs
 *   out. The tree is then empty.
 *
 * Complexity:
 * - Time: O(depth * n * m * log(m)).
 */
int train_decision_tree(const float* X, const float* y, int m, int n, int classes, int max_depth, DecisionTree* tree) {
    if (tree == NULL) {
        return -1;
    }
    *tree = (DecisionTree){0};
    if (X == NULL || y == NULL || m <= 0 || n <= 0 || classes <= 0 || max_depth < 0) {
        return -1;
    }
    if (!all_finite(X, (size_t)m * n) || !valid_labels(y, m, classes)) {
        return -1;
    }

    int* samples = malloc((size_t)m * sizeof(int));
    if (samples == NULL) {
        return -1;
    }
    for (int i = 0; i < m; i++) {
        samples[i] = i;
    }

    int status = grow_tree(X, y, n, classes, max_depth, samples, m, n, tree);
    free(samples);
    return status;
}

/**
 * Predict using a trained decision tree.
 *
 * Parameters:
 * - tree: trained tree
 * - X_test: feature matrix for prediction (m_test x features)
 * - m_test: number of test samples
 * - predictions: output array of length m_test
 *
 * Returns:
 * - 0 on success, -1 on invalid arguments or if X_test contains NAN or infinity.
 */
int predict_decision_tree(const DecisionTree* tree, const float* X_test, int m_test, float* predictions) {
    if (tree == NULL || tree->nodes == NULL || X_test == NULL || predictions == NULL || m_test <= 0) {
        return -1;
    }
    if (!all_finite(X_test, (size_t)m_test * tree->features)) {
        return -1;
    }

    for (int i = 0; i < m_test; i++) {
        predictions[i] = tree_label(tree, X_test + (size_t)i * tree->features);
    }
    return 0;
}

void free_decision_tree(DecisionTree* tree) {
    if (tree == NULL) {
        return;
    }
    free(tree->nodes);
    *tree = (DecisionTree){0};
}
