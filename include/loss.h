#ifndef LOSS_H
#define LOSS_H

/**
 * 
 */
float mean_squared_error(float* y_true, float* y_pred, int size);

/**
 * 
 */
float cross_entropy_loss(float* y_true, float* y_pred, int size);

/**
 * 
 */
float hinge_loss(float* y_true, float* y_pred, int size);

#endif