#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <iostream>

constexpr std::size_t vocab_size = 6;
constexpr std::size_t dim = 3;

using EmbeddingTable = std::array<float, vocab_size * dim>;
using Activation = std::array<float, dim>;

void lookup_embedding(const EmbeddingTable& table, std::size_t token,
                      Activation& x) {
    const float* row = table.data() + token * dim;
    std::copy_n(row, dim, x.begin());
}

int main() {
    constexpr EmbeddingTable table{
        0.25f, -0.5f,  1.0f,    // 0: BOS
        1.5f,  0.75f,  -2.0f,   // 1: ONCE
        -1.0f, 2.5f,   0.5f,    // 2: UPON
        4.0f,  -3.0f,  1.25f,   // 3: A
        3.0f,  5.5f,   -0.25f,  // 4: TIME
        -4.0f, 0.125f, 2.0f,    // 5: PERIOD
    };

    constexpr Activation bos{0.25f, -0.5f, 1.0f};
    constexpr Activation upon{-1.0f, 2.5f, 0.5f};
    constexpr Activation period{-4.0f, 0.125f, 2.0f};
    Activation x{};

    lookup_embedding(table, 2, x);
    assert(x == upon);
    std::cout << "token 2 -> [" << x[0] << ", " << x[1] << ", " << x[2]
              << "]\n";

    x[0] = 99.0f;

    assert(table[2 * dim] == upon[0]);

    lookup_embedding(table, 2, x);
    std::cout << "new embedding for x: " << x[0] << ", " << x[1] << ", " << x[2]
              << "\n";
    assert(x == upon);

    lookup_embedding(table, 0, x);
    assert(x == bos);
    lookup_embedding(table, 5, x);
    assert(x == period);

    std::cout << "Embedding checks passed\n";
}
