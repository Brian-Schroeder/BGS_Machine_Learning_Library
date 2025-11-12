#ifndef METRICES_H
#define METRICES_H

/**
 * 
 */
float accuracy_score(float* y_true, float* y_pred, int size);

/**
 * 
 */
float precision_score(float* y_true, float* y_pred, int size);

/**
 * 
 */
float recall_score(float* y_true, float* y_pred, int size);


/**
 * 
 */
float f1_score(float* y_true, float* y_pred, int size);

/**
 * 
 */
void confusion_matrix(float* y_true, float* y_pred, int size, int** matrix);

#endif