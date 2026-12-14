#ifndef MODEL_UTILS_H
#define MODEL_UTILS_H

#include <stddef.h>

/**
 * Helpers shared by the models. This header is internal to the library.
 */

/**
 * 1 if no element is NAN or infinity, else 0.
 */
int all_finite(const float* data, size_t size);

/**
 * 1 if every label is a whole number from 0 to classes - 1, else 0.
 */
int valid_labels(const float* y, int m, int classes);

/**
 * Squared distance. It puts points in the same order as the real distance, so
 * finding the nearest ones doesn't need a sqrt for every point.
 */
double squared_distance(const float* a, const float* b, int size);

#endif
