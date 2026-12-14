# BGS Machine Learning Library

A small machine learning library written from scratch in C11. It uses nothing
but the C standard library.

## What's in it

| Header | Contents |
|---|---|
| `linalg.h` | vector operations, matrix add, subtract, multiply, transpose and inverse |
| `stats.h` | mean, variance, standard deviation, min-max and z-score normalization |
| `data.h` | load a CSV file, shuffle, train/test split, pick out columns |
| `utils.h` | sigmoid, ReLU, tanh, random numbers, argmax |
| `loss.h` | mean squared error, cross-entropy, binary cross-entropy, hinge loss |
| `metrics.h` | accuracy, precision, recall, F1, confusion matrix |
| `optimizer.h` | gradient descent |
| `models/linear_regression.h` | linear regression, by least squares or gradient descent |
| `models/logistic_regression.h` | logistic regression |
| `models/kNearestNeighbors.h` | k-nearest neighbors classification |
| `models/naive_bayes.h` | Gaussian naive Bayes classification |
| `models/svm.h` | linear support vector machine |
| `models/decision_tree.h` | decision tree classification |
| `models/random_forest.h` | random forest classification |
| `models/neural_network.h` | neural network classification, with any number of hidden layers |
| `models/kmeans.h` | k-means clustering |
| `models/pca.h` | principal component analysis |

## Build and run

You need CMake and a C compiler. From the project folder:

```
cmake -S . -B build
cmake --build build
```

Run the tests:

```
ctest --test-dir build --output-on-failure
```

Run the demo, which trains every model on `data/students.csv` (made-up
data about study time and exam scores):

```
./build/demo
```

## Example

```c
#include <stdio.h>
#include "models/linear_regression.h"

int main(void) {
    /* 4 samples with 1 feature each: y = 1 + 2x */
    float X[] = {1, 2, 3, 4};
    float y[] = {3, 5, 7, 9};
    float weights[2]; /* the intercept, then one weight per feature */

    if (train_linear_regression(X, y, 4, 1, weights) != 0) {
        return 1;
    }

    float X_new[] = {10};
    float prediction;
    predict_linear_regression(weights, X_new, 1, 1, &prediction);
    printf("%.2f\n", prediction); /* 21.00 */
    return 0;
}
```

## Conventions

- **Matrices** are flat `float` arrays in row-major order. The element at row
  `r`, column `c` is `data[r * cols + c]`.
- **Errors:** functions that return an `int` status return 0 on success and -1
  on error. Functions that return a `float` result return `NAN` on error.
- **Memory:** results go into arrays that you provide. The exceptions are
  `load_csv` and `split_data`, whose results you free with `free()`, and the
  models with their own struct, which each have a matching `free_` function.
- **Labels** are 0 and 1 for logistic regression and the SVM. Naive Bayes, the
  tree models and the neural network take any number of classes, numbered from 0.
- **Normalize** the features first, except for naive Bayes, the tree models and
  `train_linear_regression`. Get the column stats from the training set and use
  them for the test set too, as `main.c` does.
- **Random results:** the SVM, random forest, neural network and k-means use
  random numbers. Call `seed_random` first to get the same result every time.
