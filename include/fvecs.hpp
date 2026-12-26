#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct MatrixF {
    std::size_t n = 0;
    std::size_t d = 0;
    std::size_t stride = 0; // padded to multiple of 16 floats (64B) for AVX2 + alignas(64)
    std::vector<float> data;

    inline const float* row(std::size_t i) const { return data.data() + i * stride; }
    inline float* row_mut(std::size_t i) { return data.data() + i * stride; }
};

struct MatrixI {
    std::size_t n = 0;
    std::size_t d = 0;
    std::vector<int32_t> data;

    inline const int32_t* row(std::size_t i) const { return data.data() + i * d; }
};

inline MatrixF load_fvecs(const std::string& path, std::size_t max_n = 0) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open fvecs: " + path);

    int32_t dim = 0;
    in.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
    if (!in || dim <= 0) throw std::runtime_error("Invalid fvecs header: " + path);

    in.seekg(0, std::ios::end);
    std::size_t fsize = static_cast<std::size_t>(in.tellg());
    std::size_t rec_bytes = sizeof(int32_t) + static_cast<std::size_t>(dim) * sizeof(float);
    std::size_t n = fsize / rec_bytes;
    if (max_n > 0 && max_n < n) n = max_n;

    MatrixF m;
    m.n = n;
    m.d = static_cast<std::size_t>(dim);
    m.stride = ((m.d + 15) / 16) * 16;
    m.data.assign(n * m.stride, 0.0f);

    in.seekg(0, std::ios::beg);
    for (std::size_t i = 0; i < n; ++i) {
        int32_t rd = 0;
        in.read(reinterpret_cast<char*>(&rd), sizeof(int32_t));
        if (rd != dim) throw std::runtime_error("Dimension mismatch in fvecs: " + path);
        in.read(reinterpret_cast<char*>(m.row_mut(i)), m.d * sizeof(float));
    }
    return m;
}

inline MatrixI load_ivecs(const std::string& path, std::size_t max_n = 0) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open ivecs: " + path);

    int32_t dim = 0;
    in.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
    if (!in || dim <= 0) throw std::runtime_error("Invalid ivecs header: " + path);

    in.seekg(0, std::ios::end);
    std::size_t fsize = static_cast<std::size_t>(in.tellg());
    std::size_t rec_bytes = sizeof(int32_t) + static_cast<std::size_t>(dim) * sizeof(int32_t);
    std::size_t n = fsize / rec_bytes;
    if (max_n > 0 && max_n < n) n = max_n;

    MatrixI m;
    m.n = n;
    m.d = static_cast<std::size_t>(dim);
    m.data.resize(n * m.d);

    in.seekg(0, std::ios::beg);
    for (std::size_t i = 0; i < n; ++i) {
        int32_t rd = 0;
        in.read(reinterpret_cast<char*>(&rd), sizeof(int32_t));
        if (rd != dim) throw std::runtime_error("Dimension mismatch in ivecs: " + path);
        in.read(reinterpret_cast<char*>(m.data.data() + i * m.d), m.d * sizeof(int32_t));
    }
    return m;
}
