#ifndef STATS_H
#define STATS_H

#include <math.h>

/**
 * 
 */
float getMean(float* data, int size);

/**
 * 
 */
float variance(float* data, int size);

/**
 * 
 */
float standard_deviation(float* data, int size);

/**
 * 
 */
int min_max_normalize(float* data, int size, float* normalized);

/**
 * 
 */
int z_score_normalize(float* data, int size, float* normalized);

#endif