// Pos-processamento: preenche buracos curtos e reduz o tremor. Roda depois da inferencia,
// entao pode olhar os quadros anteriores e os seguintes sem atrasar o movimento.
#pragma once
#include <vector>
#include <opencv2/core.hpp>

struct Track {
    std::vector<std::vector<cv::Point2f>> points;  // um conjunto por quadro (vazio = falhou)
    std::vector<int> state;
};

inline void fill_gaps(Track& t, int max_gap, bool hold_edges) {
    const int n = int(t.points.size());
    t.state.assign(n, 0);
    for (int i = 0; i < n; ++i) if (!t.points[i].empty()) t.state[i] = 1;
    int last = -1;
    for (int i = 0; i < n; ++i) {
        if (t.state[i] != 1) continue;
        const int gap = i - last - 1;
        if (last >= 0 && gap > 0 && gap <= max_gap)
            for (int j = last + 1; j < i; ++j) {
                const float a = float(j - last) / (i - last);
                for (std::size_t k = 0; k < t.points[i].size(); ++k)
                    t.points[j].push_back(t.points[last][k] * (1 - a) + t.points[i][k] * a);
                t.state[j] = 2;
            }
        if (last < 0 && hold_edges)
            for (int j = 0; j < i; ++j) { t.points[j] = t.points[i]; t.state[j] = 2; }
        last = i;
    }
    if (hold_edges && last >= 0)
        for (int j = last + 1; j < n; ++j) { t.points[j] = t.points[last]; t.state[j] = 2; }
}

// Media ponderada triangular com os vizinhos existentes.
inline void smooth(Track& t, int radius) {
    const auto source = t.points;
    const int n = int(source.size());
    for (int i = 0; i < n; ++i)
        for (std::size_t k = 0; k < source[i].size(); ++k) {
            cv::Point2f sum(0, 0);
            float total = 0;
            for (int d = -radius; d <= radius; ++d) {
                const int j = i + d;
                if (j < 0 || j >= n || source[j].empty()) continue;
                const float w = float(radius + 1 - std::abs(d));
                sum += source[j][k] * w;
                total += w;
            }
            t.points[i][k] = sum * (1 / total);
        }
}
