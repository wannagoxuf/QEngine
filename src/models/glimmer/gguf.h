#pragma once
// GGUF v2/v3 reader for the Glimmer engine (model + DFlash-2 drafter files). Single-file models only
// (the official GGUFs are not split). Read-only mmap; tensors keep their ggml dims (ne[0] innermost)
// and a pointer to their raw block data. Hardened like dsv4's load_gguf (bounds, caps, overflow checks).
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace glimmer {

struct GgTensor {
    std::string name;
    uint32_t type = 0;             // ggml type id
    std::vector<uint64_t> ne;      // ggml order: ne[0] = row length (Q4_K: multiple of 256)
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    bool sized = false;
    const uint8_t* data = nullptr; // mapped
};

struct GgFile {
    std::string path;
    int fd = -1;
    const uint8_t* base = nullptr;
    size_t size = 0;
    uint32_t version = 0;
    uint64_t alignment = 32, data_off = 0;
    std::map<std::string, std::string> kv;
    struct Arr { uint32_t et = 0; uint64_t n = 0; const uint8_t* data = nullptr; };
    std::map<std::string, Arr> arr;   // numeric arrays in place
};

class GgufModel {
public:
    GgufModel() = default;
    GgufModel(const GgufModel&) = delete;
    GgufModel& operator=(const GgufModel&) = delete;
    ~GgufModel();
    // map one file (header + every sized tensor inside the file checked); a duplicate tensor name fails
    bool add_file(const std::string& path, std::string* err);
    const GgTensor* find(const std::string& name) const;
    bool kv(const std::string& key, std::string* v) const;
    bool kv_u64(const std::string& key, uint64_t* v) const;
    bool kv_f32(const std::string& key, float* v) const;
    bool arr_i64(const std::string& key, std::vector<int64_t>* v) const;
    bool arr_bool(const std::string& key, std::vector<int>* v) const;
    const std::vector<GgTensor>& tensors() const { return t_; }
    // ggml dims helper: [ne[1], ne[0]] as (rows, cols) for a 2-d weight
    bool dims2(const GgTensor* t, uint64_t* rows, uint64_t* cols) const;

private:
    std::vector<GgFile> f_;
    std::vector<GgTensor> t_;
    std::map<std::string, size_t> idx_;
};

// block size / bytes per block of the ggml types this engine reads (0 when unknown here)
void gg_type_block(uint32_t t, int* block, int* bytes);

}  // namespace glimmer