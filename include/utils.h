#ifndef UTILS_H
#define UTILS_H

/**
 * ACTIVATION FUNCTIONS
 */

/**
 * 1 / (1 + e^-x)
 */
float sigmoid(float x);

/**
 * max(0, x)
 */
float relu(float x);

/**
 * Hyperbolic tangent. Not called tanh because the C library already has one.
 */
float tanh_activation(float x);

/**
 * MATH FUNCTIONS
 */

/**
 * Start the random number generator at a known point, for repeatable results.
 * Without this it is seeded from the clock.
 */
void seed_random(unsigned int seed);

/**
 * Random float in [min, max)
 */
float random_float(float min, float max);

/**
 * Random int in [0, limit). Returns 0 if limit <= 0.
 */
int random_int(int limit);

/**
 * Index of the largest element (the first one on a tie), or -1 on error
 */
int argmax(const float* arr, int size);

#endif
