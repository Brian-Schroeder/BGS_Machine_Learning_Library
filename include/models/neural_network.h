#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

/**
 * Neural network classifier with any number of hidden layers. Hidden layers use
 * ReLU and the output layer uses softmax. Labels are whole numbers from 0 to
 * classes - 1.
 *
 * The functions return 0 on success and -1 on error.
 */
typedef struct {
  int layerCount;   /* number of weight matrices: hidden layers + 1 */
  int* sizes;       /* layerCount + 1 layer sizes, from features to classes */
  float** weights;  /* weights[l] is sizes[l + 1] x (sizes[l] + 1). Each row
                       belongs to one neuron and starts with its intercept. */
} NeuralNetwork;

/**
 * Train on X (m x n). hidden_sizes holds the number of neurons in each of the
 * hidden_count hidden layers. Normalize the features first. Call seed_random()
 * (utils.h) first for a repeatable result.
 * Free the network with free_neural_network().
 */
int train_neural_network(const float* X, const float* y, int m, int n, int classes, const int* hidden_sizes, int hidden_count, float alpha, int epochs, int batch_size, NeuralNetwork* network);

/**
 * Predict each row of X_test. Writes m_test labels or, if return_prob is
 * non-zero, an (m_test x classes) matrix of probabilities.
 */
int predict_neural_network(const NeuralNetwork* network, const float* X_test, int m_test, int return_prob, float* predictions);

/**
 * Free the network's memory. Safe to call after a failed training run.
 */
void free_neural_network(NeuralNetwork* network);

#endif
