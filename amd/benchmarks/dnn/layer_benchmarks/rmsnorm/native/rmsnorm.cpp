/*
RMSNorm HIP kernel for gfx942
*/

#include <hip/hip_runtime.h>

extern "C" __global__
void RMSNormForward(
    const float* input,
    const float* gamma,
    float* output,
    int rows,
    int cols,
    float eps
) {
    int row = hipBlockIdx_x;
    int tid = hipThreadIdx_x;
    int stride = hipBlockDim_x;

    if (row >= rows) {
        return;
    }

    __shared__ float sums[256];

    float localSum = 0.0f;
    int base = row * cols;

    for (int c = tid; c < cols; c += stride) {
        float v = input[base + c];
        localSum += v * v;
    }

    sums[tid] = localSum;
    __syncthreads();

    for (int offset = stride >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sums[tid] += sums[tid + offset];
        }
        __syncthreads();
    }

    float invRMS = rsqrtf(sums[0] / (float)cols + eps);

    for (int c = tid; c < cols; c += stride) {
        output[base + c] = input[base + c] * invRMS * gamma[c];
    }
}

int main() {
    return 0;
}
