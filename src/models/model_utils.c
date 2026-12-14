#include <math.h>
#include "model_utils.h"

int all_finite(const float* data, size_t size) {
    for (size_t i = 0; i < size; i++) {
        if (!isfinite(data[i])) {
            return 0;
        }
    }
    return 1;
}

int valid_labels(const float* y, int m, int classes) {
    for (int i = 0; i < m; i++) {
        /* check the range first: converting a NAN or a huge float to int is undefined */
        if (!(y[i] >= 0.0f && (double)y[i] < classes) || y[i] != (float)(int)y[i]) {
            return 0;
        }
    }
    return 1;
}

double squared_distance(const float* a, const float* b, int size) {
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        double diff = (double)a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}
