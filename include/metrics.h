#ifndef METRICS_H
#define METRICS_H

/**
 * The scores return NAN if their arguments are invalid.
 */

/**
 * Fraction of predictions that match the label. Works for any class labels.
 */
float accuracy_score(const float* y_true, const float* y_pred, int size);

/**
 * TP / (TP + FP) for 0/1 labels, or 0 if nothing was predicted positive
 */
float precision_score(const float* y_true, const float* y_pred, int size);

/**
 * TP / (TP + FN) for 0/1 labels, or 0 if there are no positive samples
 */
float recall_score(const float* y_true, const float* y_pred, int size);

/**
 * Harmonic mean of precision and recall, or 0 if both are 0
 */
float f1_score(const float* y_true, const float* y_pred, int size);

/**
 * Fill matrix with [[TN, FP], [FN, TP]]. Returns 0 on success, -1 on error.
 */
int confusion_matrix(const float* y_true, const float* y_pred, int size, int matrix[2][2]);

#endif
