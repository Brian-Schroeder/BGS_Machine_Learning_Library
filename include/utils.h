#ifndef UTILS_H
#define UTILS_H


/**
 * Activation functions
 */
float sigmoid(float x);

/**
 * 
 */
float relu(float x);

/**
 * 
 */
float tanh(float x);




/**
 * MATH FUNCTIONS
 */
float random_float(float min, float max);

/**
 * 
 */
int argmax(float* arr, int size);

#endif