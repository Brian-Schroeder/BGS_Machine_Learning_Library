#ifndef NAIVE_BAYES_H
#define NAIVE_BAYES_H

/**
 * Gaussian naive Bayes: a classifier that learns the mean and variance of every
 * feature within each class. Labels are whole numbers from 0 to classes - 1.
 *
 * The functions return 0 on success and -1 on error.
 */
typedef struct {
  int classes;
  int features;
  double* logPriors;  /* log of how common each class is (length classes) */
  double* means;      /* classes x features */
  double* variances;  /* classes x features */
} NaiveBayes;

/**
 * Train on X (m x n). Free the model with free_naive_bayes().
 */
int train_naive_bayes(const float* X, const float* y, int m, int n, int classes, NaiveBayes* model);

/**
 * Predict each row of X_test. Writes m_test labels or, if return_prob is
 * non-zero, an (m_test x classes) matrix of probabilities.
 */
int predict_naive_bayes(const NaiveBayes* model, const float* X_test, int m_test, int return_prob, float* predictions);

/**
 * Free the model's memory. Safe to call after a failed training run.
 */
void free_naive_bayes(NaiveBayes* model);

#endif
