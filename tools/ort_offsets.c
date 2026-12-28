/* Prints the index of each OrtApi function the Java service calls. */
#include <stddef.h>
#include <stdio.h>
#include "onnxruntime_c_api.h"
#define P(f) printf(#f " %zu\n", offsetof(OrtApi, f) / sizeof(void *))
int main(void) {
  P(GetErrorMessage); P(CreateEnv); P(CreateSession); P(Run); P(CreateSessionOptions);
  P(SetSessionGraphOptimizationLevel); P(SetIntraOpNumThreads); P(SetInterOpNumThreads); P(DisableCpuMemArena);
  P(CreateTensorWithDataAsOrtValue); P(GetTensorMutableData); P(GetTensorTypeAndShape); P(GetDimensionsCount); P(GetDimensions);
  P(CreateCpuMemoryInfo); P(ReleaseStatus); P(ReleaseValue); P(ReleaseTensorTypeAndShapeInfo); P(ReleaseSessionOptions);
  return 0;
}
