cmake_minimum_required(VERSION 3.15)
project(BGS_Machine_Learning_Library C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(bgs_ml STATIC
  src/data.c
  src/linalg.c
  src/loss.c
  src/metrics.c
  src/optimizer.c
  src/stats.c
  src/utils.c
  src/models/decision_tree.c
  src/models/kNearestNeighbors.c
  src/models/kmeans.c
  src/models/linear_model.c
  src/models/linear_regression.c
  src/models/logistic_regression.c
  src/models/model_utils.c
  src/models/naive_bayes.c
  src/models/neural_network.c
  src/models/pca.c
  src/models/random_forest.c
  src/models/svm.c
)
target_include_directories(bgs_ml PUBLIC include)
if(UNIX)
  target_link_libraries(bgs_ml PUBLIC m)
endif()

add_executable(demo main.c)
target_link_libraries(demo PRIVATE bgs_ml)

enable_testing()
add_executable(tests tests/tests.c)
target_link_libraries(tests PRIVATE bgs_ml)
add_test(NAME tests COMMAND tests)
