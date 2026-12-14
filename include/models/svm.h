#ifndef SVM_H
#define SVM_H

/**
 * Linear support vector machine for two classes, labelled 0 and 1.
 *
 * The weights have n + 1 elements: weights[0] is the intercept and
 * weights[j + 1] belongs to feature j.
 *
 * The functions return 0 on success and -1 on error.
 */

/**
 * Train on X (m x n). A larger C fits the training data more closely, and a
 * smaller C gives a wider margin. Normalize the features first.
 */
int train_svm(const float* X, const float* y, int m, int n, float C, int iterations, float* weights);

/**
 * Write one prediction per row of X_test into predictions (length m_test): the
 * raw score if return_score is non-zero, else a 0/1 label.
 */
int predict_svm(const float* weights, const float* X_test, int m_test, int n, int return_score, float* predictions);

#endif
