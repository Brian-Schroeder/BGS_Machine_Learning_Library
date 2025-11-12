#include <math.h>
/**
 * z is usually the result of a dot product
 * 
 * sigmoid formula = (1) / (1 + e^(z))
 * 
 * returns a float that resembles the predicted probability 0-1. 
 */
float sigmoid(float z) {
    float result = (1) / (1 + expf(z));
    return result;
}

/**
 * This function trains the logistic regression model using input features and labels, it updates the models weights by applying grdient descent
 * 
 * Feature matrix X (2D array: samples × features)
 * Labels y (1D array)
 * Number of samples n
 * Number of features m
 * Learning rate
 * Number of iterations (or convergence criteria)
 * Initial weights (or create them inside)
 * 
 * 
 * 
 * 
 * 
 * 
 * returns the final trained weights
 * 
 */
train_logistic_regression() {

}

/**
 * Predict class labels or probabilities using trained logistic regression.
 *
 * Parameters:
 * - weights: trained model parameters
 * - X_test: feature matrix for prediction
 * - m_test: number of test samples
 * - return_prob: if non-zero, return probabilities instead of class labels
 *
 * Returns:
 * - array of predictions (implementation-specific). If returning probabilities,
 *   values are in (0,1).
 */
predict_logistic_regression() {

}