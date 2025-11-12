
/**
 * Gradient descent optimizer.
 *
 * Parameters:
 * - weights: model parameters (length n) updated in-place
 * - X: feature matrix (m samples x n features)
 * - y: labels (length m)
 * - m: number of training samples
 * - n: number of features / parameters
 * - alpha: learning rate
 * - iterations: number of iterations to run
 *
 * Behaviour:
 * - updates `weights` using the gradient of the loss computed over X and y.
 */
gradient_descent(float* weights, float** X, float* y, int m, int n, float alpha, int iterations) {

}

/**
 * Compute the training cost for given weights.
 *
 * Parameters:
 * - weights: model parameters
 * - X: feature matrix (m x n)
 * - y: labels (length m)
 * - m: number of samples
 * - n: number of features
 *
 * Returns:
 * - numeric cost (float) indicating model error over the dataset.
 */
compute_cost(float* weights, float** X, float* y, int m, int n) {

}