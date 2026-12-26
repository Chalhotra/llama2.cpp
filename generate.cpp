#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <string_view>

enum Token : std::size_t {
    BOS,
    ONCE,
    UPON,
    A,
    TIME,
    PERIOD,
    VOCAB
};  // these are supposed to stand for numbers 0,1,2,3,4,5,6 for better
    // readibility

using Scores = std::array<float, VOCAB>;

constexpr std::array<std::string_view, VOCAB> pieces{"",   "Once",  " upon",
                                                     " a", " time", "."};

// Row = current token. Column = candidate next token.
constexpr std::array<Scores, VOCAB> scores{{
    // BOS  ONCE  UPON    A  TIME  PERIOD
    {0, 2, 0, 0, 9, 0},  // BOS
    {0, 0, 8, 0, 0, 0},  // ONCE
    {0, 0, 0, 8, 0, 0},  // UPON
    {0, 0, 0, 0, 8, 0},  // A
    {0, 0, 0, 0, 0, 8},  // TIME
    {8, 0, 0, 0, 0, 0},  // PERIOD
}};

const Scores& toy_forward(Token token) { return scores[token]; }

Token greedy_next(const Scores& logits) {
    const auto best = std::max_element(logits.begin(), logits.end());
    return static_cast<Token>(best - logits.begin());
}

int main() {
    constexpr std::array prompt{BOS};
    constexpr std::size_t steps = 12;
    Token token = prompt.front();

    for (std::size_t pos = 0; pos < steps; ++pos) {
        const Scores& logits = toy_forward(token);

        const Token next =
            (pos + 1 < prompt.size())
                ? prompt[pos + 1]
                : greedy_next(logits);  // picks the next prompt token if the
                                        // current pos+1 < prompt.size()
                                        // otherwise does the greedy_next,
                                        // can
                                        // be randomized later with
                                        // temperature

        // const Token next = greedy_next(logits);

        if (next == BOS) {
            break;
        }
        std::cout << pieces[next] << std::flush;
        token = next;
    }
    std::cout << '\n';
}