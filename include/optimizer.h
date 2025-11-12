#ifndef OPTIMIZER_H
#define OPTIMIZER_H


/**
 * 
 */
void gradient_descent(float* weights, float** X, float* y, int m, int n, float alpha, int iterations);

/**
 * 
 */
float compute_cost(float* weights, float** X, float* y, int m, int n);

#endif