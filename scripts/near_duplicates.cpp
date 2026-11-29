// Enumerate every pair of strings whose sets of character 5-grams have
// Jaccard similarity >= 4/5. Input: one normalized UTF-8 text per line.
// Output: zero-based line numbers, in TSV. No approximate neighbor search.
#include <algorithm>
#include <array>
#include <codecvt>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <locale>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

using Gram = std::array<char32_t, 5>;
using Grams = std::vector<uint32_t>;
struct GramHash {
    size_t operator()(const Gram& gram) const {
        size_t h = 2166136261u;
        for (auto ch : gram) h = (h ^ ch) * 16777619u;
        return h;
    }
};

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::ifstream input(argv[1]);
    std::ofstream output(argv[2]);
    if (!input || !output) return 3;
    std::vector<Grams> docs;
    std::vector<uint32_t> counts;
    size_t vocab = 0;
    {
        std::unordered_map<Gram, uint32_t, GramHash> dictionary;
        std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> unicode;
        std::string line;
        while (std::getline(input, line)) {
            auto chars = unicode.from_bytes(line);
            if (chars.size() < 5) chars.resize(5, 0);
            Grams ids;
            for (size_t i = 0; i + 5 <= chars.size(); ++i) {
                Gram gram;
                std::copy_n(chars.begin() + i, 5, gram.begin());
                auto [it, fresh] = dictionary.try_emplace(gram, dictionary.size());
                if (fresh) counts.push_back(0);
                ids.push_back(it->second);
            }
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            for (auto id : ids) ++counts[id];
            docs.push_back(std::move(ids));
        }
        vocab = dictionary.size();
    }
    std::vector<uint32_t> order(vocab);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        return counts[a] < counts[b] || (counts[a] == counts[b] && a < b);
    });
    for (uint32_t i = 0; i < order.size(); ++i) counts[order[i]] = i;
    for (auto& doc : docs) {
        for (auto& gram : doc) gram = counts[gram];
        std::sort(doc.begin(), doc.end());
    }
    std::vector<int> by_size(docs.size());
    std::iota(by_size.begin(), by_size.end(), 0);
    std::stable_sort(by_size.begin(), by_size.end(), [&](int a, int b) {
        return docs[a].size() < docs[b].size();
    });
    // Qualifying sets must overlap in their rarest (n-ceil(0.8*n)+1)
    // terms, since their intersection is at least ceil(0.8*max(n,m)).
    std::unordered_map<uint32_t, std::vector<int>> index;
    std::vector<int> last_checked(docs.size(), -1);
    size_t checked = 0, matched = 0;
    for (int i : by_size) {
        const auto& a = docs[i];
        const int n = a.size();
        const int min_size = (4*n+4)/5;
        const int prefix_size = n-min_size+1;
        for (int k = 0; k < prefix_size; ++k) {
            auto& postings = index[a[k]];
            for (auto it = postings.rbegin(); it != postings.rend(); ++it) {
                const int j = *it;
                const auto& b = docs[j];
                const int m = b.size();
                if (m < min_size) break;
                if (last_checked[j] == i) continue;
                last_checked[j] = i;
                int x = 0, y = 0, overlap = 0;
                const int needed = (4*(n+m)+8)/9;
                ++checked;
                while (overlap < needed && overlap + std::min(n-x,m-y) >= needed) {
                    if (a[x] == b[y]) { ++x; ++y; ++overlap; }
                    else if (a[x] < b[y]) ++x;
                    else ++y;
                }
                if (overlap >= needed) {
                    output << i << '\t' << j << '\n';
                    ++matched;
                }
            }
        }
        for (int k = 0; k < prefix_size; ++k) index[a[k]].push_back(i);
    }
    std::cerr << "5-gram Jaccard: " << docs.size() << " texts, "
              << checked << " verified candidate pairs, " << matched << " matches.\n";
}
