/**
 * data = An array of floats
 * size = the number of elements in the array "data"
 */
float getMean(float* data, int size) {
    float sum = 0;
    for (int i = 0; i < size; i++) {
        sum += data[i];
    }
    float mean = sum / size;
    return mean;
}

/**
 * Variance = (1/n) * (top of summation(n))(summation symbol)(bottom of summation: i=1) ((x_i - mean)^2)
 */
int variance(float* data, int size) {
    float mean = getMean(data, size);
    float sumSquaredDiff = 0;
    for (int i = 0; i < size; i++) {
        float diff = data[i] - mean;
        sumSquaredDiff += diff * diff;
    }
    float var = sumSquaredDiff / size;
    return var;
}

/**
 * sqrt((summation((x_i - mean)^2)) / (n - 1))
 */
float standard_deviation(float* data, int size) {
    float stdDev = 0;
    float mean = getMean(data, size);
    /* get the variance */
    float var = variance(data, size); 
    /* devide by (n-1) */
    stdDev = var / (size - 1);
    /* sqrt */
    stdDev = sqrt(stdDev);
    return stdDev;
}

/**
 * Min-max normalize an array into the range [0,1].
 *
 * Parameters:
 * - data: input array of length `size`
 * - size: number of elements
 * - normalized: output buffer (length `size`) where normalized values are written
 *
 * Returns:
 * - integer status code (0 on success). Caller must ensure `normalized` is allocated.
 */
int min_max_normalize(float* data, int size, float* normalized) {
    
}

/**
 * Z-score normalize an array: (x - mean) / stddev.
 *
 * Parameters:
 * - data: input array of length `size`
 * - size: number of elements
 * - normalized: output buffer (length `size`) where normalized values are written
 *
 * Returns:
 * - integer status code (0 on success). If stddev is zero, should handle
 *   division-by-zero appropriately.
 */
int z_score_normalize(float* data, int size, float* normalized) {

}
