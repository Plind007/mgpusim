// RMSNorm forward kernel for GCN3 path.
__kernel void RMSNormForward(
    __global const float* input,
    __global const float* gamma,
    __global float* output,
    const int rows,
    const int cols,
    const float eps
) {
    int row = get_group_id(0);
    int lid = get_local_id(0);
    int lsize = get_local_size(0);

    if (row >= rows) {
        return;
    }

    __local float sums[256];
    float localSum = 0.0f;
    int base = row * cols;

    for (int c = lid; c < cols; c += lsize) {
        float v = input[base + c];
        localSum += v * v;
    }

    sums[lid] = localSum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int offset = lsize >> 1; offset > 0; offset >>= 1) {
        if (lid < offset) {
            sums[lid] += sums[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float invRMS = native_rsqrt(sums[0] / (float)cols + eps);

    for (int c = lid; c < cols; c += lsize) {
        output[base + c] = input[base + c] * invRMS * gamma[c];
    }
}
