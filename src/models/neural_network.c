#include <math.h>
#include <stdlib.h>
#include "../../include/utils.h"
#include "../../include/models/neural_network.h"
#include "model_utils.h"

/**
 * Number of weights going into layer l + 1: one per input plus the intercept,
 * for every neuron.
 */
static size_t weightCount(const NeuralNetwork* network, int l) {
    return (size_t)network->sizes[l + 1] * ((size_t)network->sizes[l] + 1);
}

/**
 * Number of neurons in all the layers, counting the inputs.
 */
static size_t neuronCount(const NeuralNetwork* network) {
    size_t total = 0;
    for (int l = 0; l <= network->layerCount; l++) {
        total += network->sizes[l];
    }
    return total;
}

/**
 * Allocate the network and give it random starting weights.
 * Returns 0 on success, or -1 with an empty network if memory runs out.
 */
static int createNetwork(NeuralNetwork* network, int n, const int* hidden_sizes, int hidden_count, int classes) {
    network->layerCount = hidden_count + 1;
    network->sizes = malloc(((size_t)hidden_count + 2) * sizeof(int));
    network->weights = calloc((size_t)hidden_count + 1, sizeof(float*));
    if (network->sizes == NULL || network->weights == NULL) {
        free_neural_network(network);
        return -1;
    }

    network->sizes[0] = n;
    for (int l = 0; l < hidden_count; l++) {
        network->sizes[l + 1] = hidden_sizes[l];
    }
    network->sizes[hidden_count + 1] = classes;

    for (int l = 0; l < network->layerCount; l++) {
        int inputs = network->sizes[l];
        size_t count = weightCount(network, l);
        network->weights[l] = malloc(count * sizeof(float));
        if (network->weights[l] == NULL) {
            free_neural_network(network);
            return -1;
        }

        /* He initialization: this range keeps the values about the same size
           from one ReLU layer to the next. Intercepts start at 0. */
        float limit = sqrtf(6.0f / inputs);
        for (size_t i = 0; i < count; i++) {
            int isIntercept = i % ((size_t)inputs + 1) == 0;
            network->weights[l][i] = isIntercept ? 0.0f : random_float(-limit, limit);
        }
    }
    return 0;
}

/**
 * Run one sample through the network. values holds the output of every neuron,
 * one layer after another, starting with the inputs and ending with the
 * probability of each class.
 */
static void forward(const NeuralNetwork* network, const float* row, double* values) {
    for (int j = 0; j < network->sizes[0]; j++) {
        values[j] = row[j];
    }

    const double* in = values;
    for (int l = 0; l < network->layerCount; l++) {
        int inputs = network->sizes[l];
        int outputs = network->sizes[l + 1];
        double* out = values + (in - values) + inputs;
        int isLast = l == network->layerCount - 1;

        for (int r = 0; r < outputs; r++) {
            const float* w = network->weights[l] + (size_t)r * ((size_t)inputs + 1);
            double sum = w[0];
            for (int c = 0; c < inputs; c++) {
                sum += w[c + 1] * in[c];
            }
            out[r] = isLast || sum > 0.0 ? sum : 0.0; /* ReLU, except at the end */
        }

        if (isLast) {
            /* softmax: e^x / sum(e^x). Subtracting the largest first keeps exp()
               from overflowing and doesn't change the result. */
            double largest = out[0];
            for (int r = 1; r < outputs; r++) {
                largest = fmax(largest, out[r]);
            }
            double sum = 0.0;
            for (int r = 0; r < outputs; r++) {
                out[r] = exp(out[r] - largest);
                sum += out[r];
            }
            for (int r = 0; r < outputs; r++) {
                out[r] /= sum;
            }
        }
        in = out;
    }
}

/**
 * Backpropagation: add the gradient of one sample's cross-entropy loss to
 * gradients, which holds one matrix per layer with the same shape as the
 * weights. values comes from forward(), and errors has the same layout.
 *
 * Works backwards from the output. The error of a neuron is how much the loss
 * changes when the neuron's sum changes.
 */
static void backward(const NeuralNetwork* network, const double* values, int label, double* errors, double** gradients) {
    size_t start = neuronCount(network) - network->sizes[network->layerCount];

    /* softmax with cross-entropy has a simple error: probability - target */
    for (int r = 0; r < network->sizes[network->layerCount]; r++) {
        errors[start + r] = values[start + r] - (r == label ? 1.0 : 0.0);
    }

    for (int l = network->layerCount - 1; l >= 0; l--) {
        int inputs = network->sizes[l];
        int outputs = network->sizes[l + 1];
        const double* outErrors = errors + start;
        start -= inputs;
        const double* in = values + start;
        double* inErrors = errors + start;

        for (int c = 0; c < inputs; c++) {
            inErrors[c] = 0.0;
        }
        for (int r = 0; r < outputs; r++) {
            size_t offset = (size_t)r * ((size_t)inputs + 1);
            const float* w = network->weights[l] + offset;
            double* gradient = gradients[l] + offset;
            gradient[0] += outErrors[r];
            for (int c = 0; c < inputs; c++) {
                gradient[c + 1] += outErrors[r] * in[c];
                /* a ReLU that output 0 passes no error back */
                if (in[c] > 0.0) {
                    inErrors[c] += outErrors[r] * w[c + 1];
                }
            }
        }
    }
}

/**
 * Train with mini-batch gradient descent.
 * Returns 0 on success, -1 if memory runs out or the weights diverge.
 */
static int descend(NeuralNetwork* network, const float* X, const float* y, int m, float alpha, int epochs, int batch_size) {
    int n = network->sizes[0];
    int status = -1;
    double* values = malloc(neuronCount(network) * sizeof(double));
    double* errors = malloc(neuronCount(network) * sizeof(double));
    int* order = malloc((size_t)m * sizeof(int));
    double** gradients = calloc(network->layerCount, sizeof(double*));
    if (values == NULL || errors == NULL || order == NULL || gradients == NULL) {
        goto cleanup;
    }
    for (int l = 0; l < network->layerCount; l++) {
        gradients[l] = malloc(weightCount(network, l) * sizeof(double));
        if (gradients[l] == NULL) {
            goto cleanup;
        }
    }
    for (int i = 0; i < m; i++) {
        order[i] = i;
    }

    for (int epoch = 0; epoch < epochs; epoch++) {
        for (int i = m - 1; i > 0; i--) {
            int j = random_int(i + 1);
            int tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }

        for (int start = 0; start < m;) {
            int size = m - start < batch_size ? m - start : batch_size;

            for (int l = 0; l < network->layerCount; l++) {
                size_t count = weightCount(network, l);
                for (size_t i = 0; i < count; i++) {
                    gradients[l][i] = 0.0;
                }
            }

            for (int i = start; i < start + size; i++) {
                forward(network, X + (size_t)order[i] * n, values);
                backward(network, values, (int)y[order[i]], errors, gradients);
            }

            for (int l = 0; l < network->layerCount; l++) {
                size_t count = weightCount(network, l);
                for (size_t i = 0; i < count; i++) {
                    float* weight = &network->weights[l][i];
                    *weight = (float)(*weight - alpha * gradients[l][i] / size);
                    if (!isfinite(*weight)) {
                        goto cleanup;
                    }
                }
            }
            start += size;
        }
    }
    status = 0;

cleanup:
    for (int l = 0; gradients != NULL && l < network->layerCount; l++) {
        free(gradients[l]);
    }
    free(gradients);
    free(values);
    free(errors);
    free(order);
    return status;
}

/**
 * Train a neural network classifier.
 *
 * Minimizes the cross-entropy loss with mini-batch gradient descent: the
 * weights are updated after every batch_size samples, and an epoch is one pass
 * over all the samples in a random order.
 *
 * Parameters:
 * - X: feature matrix in row-major order (m x n). Normalize it first with
 *   column_stats() and normalize_columns().
 * - y: labels, whole numbers from 0 to classes - 1 (length m)
 * - m: number of samples
 * - n: number of features
 * - classes: number of classes
 * - hidden_sizes: number of neurons in each hidden layer (length hidden_count)
 * - hidden_count: number of hidden layers. With 0, hidden_sizes may be NULL and
 *   the network is the same as multi-class logistic regression.
 * - alpha: learning rate, e.g. 0.05
 * - epochs: number of passes over the samples, e.g. 200
 * - batch_size: samples per update, e.g. 16
 * - network: where to store the trained network
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if X contains NAN or infinity, if memory runs out,
 *   or if alpha is so large that the weights diverge. The network is then empty.
 *
 * Complexity:
 * - Time: O(epochs * m * number of weights).
 */
int train_neural_network(const float* X, const float* y, int m, int n, int classes, const int* hidden_sizes, int hidden_count, float alpha, int epochs, int batch_size, NeuralNetwork* network) {
    if (network == NULL) {
        return -1;
    }
    *network = (NeuralNetwork){0};
    if (X == NULL || y == NULL || m <= 0 || n <= 0 || classes <= 0) {
        return -1;
    }
    if (hidden_count < 0 || (hidden_count > 0 && hidden_sizes == NULL)) {
        return -1;
    }
    for (int l = 0; l < hidden_count; l++) {
        if (hidden_sizes[l] <= 0) {
            return -1;
        }
    }
    if (!(alpha > 0.0f) || epochs < 0 || batch_size <= 0) {
        return -1;
    }
    if (!all_finite(X, (size_t)m * n) || !valid_labels(y, m, classes)) {
        return -1;
    }

    if (createNetwork(network, n, hidden_sizes, hidden_count, classes) != 0) {
        return -1;
    }
    if (descend(network, X, y, m, alpha, epochs, batch_size) != 0) {
        free_neural_network(network);
        return -1;
    }
    return 0;
}

/**
 * Predict using a trained neural network.
 *
 * Parameters:
 * - network: trained network
 * - X_test: feature matrix for prediction (m_test x features)
 * - m_test: number of test samples
 * - return_prob: if non-zero, return probabilities instead of class labels
 * - predictions: output array, of length m_test for labels or
 *   m_test * classes for probabilities
 *
 * Returns:
 * - 0 on success.
 * - -1 on invalid arguments, if X_test contains NAN or infinity, or if memory
 *   runs out.
 */
int predict_neural_network(const NeuralNetwork* network, const float* X_test, int m_test, int return_prob, float* predictions) {
    if (network == NULL || network->weights == NULL || X_test == NULL || predictions == NULL || m_test <= 0) {
        return -1;
    }
    int n = network->sizes[0];
    int classes = network->sizes[network->layerCount];
    if (!all_finite(X_test, (size_t)m_test * n)) {
        return -1;
    }

    double* values = malloc(neuronCount(network) * sizeof(double));
    if (values == NULL) {
        return -1;
    }
    const double* probabilities = values + neuronCount(network) - classes;

    for (int i = 0; i < m_test; i++) {
        forward(network, X_test + (size_t)i * n, values);
        if (return_prob) {
            for (int c = 0; c < classes; c++) {
                predictions[(size_t)i * classes + c] = (float)probabilities[c];
            }
        } else {
            int best = 0;
            for (int c = 1; c < classes; c++) {
                if (probabilities[c] > probabilities[best]) {
                    best = c;
                }
            }
            predictions[i] = (float)best;
        }
    }

    free(values);
    return 0;
}

void free_neural_network(NeuralNetwork* network) {
    if (network == NULL) {
        return;
    }
    for (int l = 0; network->weights != NULL && l < network->layerCount; l++) {
        free(network->weights[l]);
    }
    free(network->weights);
    free(network->sizes);
    *network = (NeuralNetwork){0};
}
