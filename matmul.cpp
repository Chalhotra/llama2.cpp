#include <iostream>
#include <cassert>

template <std::size_t N, std::size_t D>
void matmul(std::array<float, D>& xout, const std::array<float, N>& x,
            const std::array<float, N * D>& w) {
    for (std::size_t i = 0; i < D; i++) {
        float sum = 0.0f;
        for (std::size_t j = 0; j < N; j++) {
            sum += w[i * N + j] * x[j];
        }

        xout[i] = sum;
    }
}

int main() {
    constexpr std::array<float, 6> w{
        2.0f, 1.0f, -2.0f, -1.0f, 2.0f, 4.0f,
    };

    constexpr std::array<float, 3> x{-1.0f, 2.5f, 0.5f};
    constexpr std::array<float, 2> expected_xout{-0.5f, 8.0f};
    std::array<float, 2> xout;

    matmul(xout, x, w);
    assert(xout == expected_xout);
    std::cout << "W * x = [" << xout[0] << ", " << xout[1] << "]\n";

    constexpr std::array<float, 3> second_column_input{0.0f, 1.0f, 0.0f};
    constexpr std::array<float, 2> second_column{1.0f, 2.0f};
    matmul(xout, second_column_input, w);
    assert(xout == second_column);
    std::cout << "W * [0, 1, 0] = [" << xout[0] << ", " << xout[1] << "]\n";
}