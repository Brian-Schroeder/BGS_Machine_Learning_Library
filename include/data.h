#ifndef DATA_H
#define DATA_H

#include <stdlib.h>

/**
 * 
 */
void load_csv(const char* filename, float*** data, int* rows, int* cols);

/**
 * 
 */
void shuffle_data(float** data, int rows, int cols);

/**
 * 
 */
void split_data(float** data, int rows, int cols, float trainRatio, float*** xTrain, float*** XTest, int* trainRows, int* testRows);


#endif