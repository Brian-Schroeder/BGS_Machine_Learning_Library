#ifndef LOSS_H
#define LOSS_H

/**
 * Every function here returns NAN if its arguments are invalid.
 */

/**
 * Mean of (y_true - y_pred)^2
 */
float mean_squared_error(const float* y_true, const float* y_pred, int size);

/**
 * Categorical cross-entropy of one sample over `size` classes
 */
float cross_entropy_loss(const float* y_true, const float* y_pred, int size);

/**
 * Mean cross-entropy of `size` samples with 0/1 labels (logistic regression)
 */
float binary_cross_entropy_loss(const float* y_true, const float* y_pred, int size);

/**
 * Mean hinge loss of `size` samples with -1/+1 labels
 */
float hinge_loss(const float* y_true, const float* y_pred, int size);

#endif
