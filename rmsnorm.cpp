#include <iostream>
#include <vector>

void rmsnorm(std::vector<float>& out, std::vector<float>& x,
             std::vector<float>& weights) {
    float epsilon = 1e-5f;
    float sum_of_squares = 0.0f;
    int size = x.size();
    for (int i = 0; i < size; i++) {
        sum_of_squares += x[i] * x[i];
    }

    sum_of_squares = sum_of_squares / static_cast<float>(size);

    float inv_rms = 1.0f / std::sqrt(sum_of_squares + epsilon);

    for (int i = 0; i < size; i++) {
        out[i] = (inv_rms * x[i]) * weights[i];
    }
}
