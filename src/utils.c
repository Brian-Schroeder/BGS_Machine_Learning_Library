#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>
#include "../include/utils.h"

/**
 * Sigmoid activation function: 1 / (1 + e^(-x)).
 *
 * Parameters:
 * - x: input value (float), usually the result of a dot product
 *
 * Returns:
 * - sigmoid(x) in the range (0,1). Very large inputs round to exactly 0 or 1.
 */
float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/**
 * ReLU activation function: max(0, x).
 *
 * Parameters:
 * - x: input value
 *
 * Returns:
 * - activation result as float.
 */
float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

/**
 * Hyperbolic tangent activation function.
 *
 * Parameters:
 * - x: input value
 *
 * Returns:
 * - tanh(x) in range (-1, 1).
 */
float tanh_activation(float x) {
    return tanhf(x);
}


/**
 * State of the random number generator, shared by every function below.
 */
static uint64_t randomState = 0;
static int seeded = 0;

/**
 * Next 64 random bits, using the SplitMix64 algorithm.
 *
 * C's own rand() is not used because it only has 15 bits on Windows, which is
 * too few to shuffle a dataset with more than 32768 rows.
 */
static uint64_t nextRandom(void) {
    if (!seeded) {
        seed_random((unsigned int)time(NULL));
    }
    randomState += 0x9E3779B97F4A7C15ULL;
    uint64_t z = randomState;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/**
 * Seed the random number generator.
 *
 * Parameters:
 * - seed: the same seed always gives the same sequence of random numbers
 */
void seed_random(unsigned int seed) {
    randomState = seed;
    seeded = 1;
}

/**
 * Generate a random float uniformly in [min, max).
 *
 * Parameters:
 * - min: lower bound
 * - max: upper bound
 *
 * Returns:
 * - random float value in the requested interval. Returns min if max <= min.
 */
float random_float(float min, float max) {
    if (!(max > min)) {
        return min;
    }
    /* the top 24 bits fit a float exactly, giving a fraction in [0, 1) */
    double fraction = (double)(nextRandom() >> 40) / 16777216.0;
    float result = (float)(min + fraction * ((double)max - min));
    /* rounding to float can land on max, which is outside the interval */
    return result < max ? result : nextafterf(max, min);
}

/**
 * Generate a random int uniformly in [0, limit).
 *
 * Parameters:
 * - limit: upper bound (not included)
 *
 * Returns:
 * - random int in the requested interval. Returns 0 if limit <= 0.
 */
int random_int(int limit) {
    if (limit <= 0) {
        return 0;
    }
    return (int)(nextRandom() % (uint64_t)limit);
}

/**
 * Return the index of the largest element in an array.
 *
 * Parameters:
 * - arr: array of floats
 * - size: number of elements
 *
 * Returns:
 * - index (int) of the maximum element, or the first of them on a tie.
 * - -1 if arr is NULL or size <= 0.
 *
 * Notes:
 * - NAN elements are skipped, unless every element is NAN.
 */
int argmax(const float* arr, int size) {
    if (arr == NULL || size <= 0) {
        return -1;
    }

    int best = 0;
    for (int i = 1; i < size; i++) {
        if (arr[i] > arr[best] || (isnan(arr[best]) && !isnan(arr[i]))) {
            best = i;
        }
    }
    return best;
}
