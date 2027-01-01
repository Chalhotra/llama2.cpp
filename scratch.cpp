#include <iostream>
#include <charconv>
#include <string>
#include <string_view>


int main () {
    
    std::string_view pieces[4]{"<0xF0>", "<0x9F>", "<0x98>", "<0x9E>"};
    for(auto &piece: pieces){
    if (piece.size() == 6 && piece.substr(0, 3) == "<0x" &&
        piece.back() == '>') {
        const char* first = piece.data() + 3;
        const char* end = first + 2;
        unsigned int byte = 0;

        const auto result = std::from_chars(first, end, byte, 16);
        if (result.ec == std::errc{} && result.ptr == end) {
            std::cout << std::string(1, static_cast<char>(byte));
        }
    }
    }



    }
