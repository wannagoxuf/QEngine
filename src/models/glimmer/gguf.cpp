// GGUF v2/v3 reader (gguf.h): own implementation of the documented container format, single-file models.
#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <set>

namespace glimmer {

namespace {
constexpr uint64_t MAX_KEY = 65536, MAX_NAME = 4096, MAX_STR = 1u << 26;
struct Cur {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <class T> T get() {
        T v{};
        if ((size_t)(end - p) < sizeof(T)) { ok = false; return v; }
        memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str(uint64_t cap, bool keep = true) {
        const uint64_t n = get<uint64_t>();
        if (!ok || n > cap || (uint64_t)(end - p) < n) { ok = false; return {}; }
        std::string s = keep ? std::string((const char*)p, n) : std::string();
        p += n;
        return s;
    }
};
// ggml value types: 0 u8 1 i8 2 u16 3 i16 4 u32 5 i32 6 f32 7 bool 8 string 9 array 10 u64 11 i64 12 f64
size_t scalar_size(uint32_t t) {
    static const size_t s[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return t < 13 ? s[t] : 0;
}
std::string read_value(Cur& c, uint32_t t) {
    char b[64];
    switch (t) {
        case 0: { snprintf(b, sizeof b, "%u", (unsigned)c.get<uint8_t>()); return b; }
        case 1: { snprintf(b, sizeof b, "%d", (int)c.get<int8_t>()); return b; }
        case 2: { snprintf(b, sizeof b, "%u", (unsigned)c.get<uint16_t>()); return b; }
        case 3: { snprintf(b, sizeof b, "%d", (int)c.get<int16_t>()); return b; }
        case 4: { snprintf(b, sizeof b, "%u", c.get<uint32_t>()); return b; }
        case 5: { snprintf(b, sizeof b, "%d", c.get<int32_t>()); return b; }
        case 6: { snprintf(b, sizeof b, "%g", c.get<float>()); return b; }
        case 7: return c.get<uint8_t>() ? "true" : "false";
        case 8: return c.str(MAX_STR);
        case 10: { snprintf(b, sizeof b, "%llu", (unsigned long long)c.get<uint64_t>()); return b; }
        case 11: { snprintf(b, sizeof b, "%lld", (long long)c.get<int64_t>()); return b; }
        case 12: { snprintf(b, sizeof b, "%g", c.get<double>()); return b; }
        case 9: {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t n = c.get<uint64_t>();
            if (!c.ok) return {};
            if (et == 8) {
                if (n > (uint64_t)(c.end - c.p) / 8) { c.ok = false; return {}; }
                for (uint64_t i = 0; i < n && c.ok; i++) c.str(MAX_STR, false);
            } else {
                const size_t es = scalar_size(et);
                if (!es || n > (uint64_t)(c.end - c.p) / es) { c.ok = false; return {}; }
                c.p += es * n;
            }
            snprintf(b, sizeof b, "[%llu x t%u]", (unsigned long long)n, et);
            return b;
        }
    }
    c.ok = false;
    return {};
}
}  // namespace

void gg_type_block(uint32_t t, int* block, int* bytes) {
    *block = 0; *bytes = 0;
    switch (t) {
        case 0: *block = 1; *bytes = 4; break;    // F32
        case 1: *block = 1; *bytes = 2; break;    // F16
        case 8: *block = 32; *bytes = 34; break;  // Q8_0
        case 12: *block = 256; *bytes = 144; break;  // Q4_K
        case 14: *block = 256; *bytes = 210; break;  // Q6_K
        case 30: *block = 1; *bytes = 2; break;   // BF16
    }
}

GgufModel::~GgufModel() {
    for (auto& f : f_) {
        if (f.base) munmap((void*)f.base, f.size);
        if (f.fd >= 0) close(f.fd);
    }
}

bool GgufModel::add_file(const std::string& path, std::string* err) {
    GgFile F;
    F.path = path;
    auto fail = [&](const std::string& m) {
        if (err) *err = path + ": " + m;
        if (F.base) munmap((void*)F.base, F.size);
        if (F.fd >= 0) close(F.fd);
        return false;
    };
    F.fd = open(path.c_str(), O_RDONLY);
    if (F.fd < 0) return fail("open");
    struct stat sb;
    if (fstat(F.fd, &sb) != 0) return fail("stat");
    F.size = (size_t)sb.st_size;
    if (F.size < 24) return fail("too small for a GGUF header");
    void* m = mmap(nullptr, F.size, PROT_READ, MAP_SHARED, F.fd, 0);
    if (m == MAP_FAILED) return fail("mmap");
    F.base = (const uint8_t*)m;
    madvise(m, F.size, MADV_RANDOM);
    Cur c{F.base, F.base + F.size};
    const uint32_t magic = c.get<uint32_t>();
    F.version = c.get<uint32_t>();
    if (magic != 0x46554747u) return fail("not a GGUF file");
    if (F.version < 2 || F.version > 3) return fail("GGUF version " + std::to_string(F.version));
    const uint64_t nt = c.get<uint64_t>(), nkv = c.get<uint64_t>();
    if (nt > F.size / 12 || nkv > F.size / 12) return fail("implausible tensor / kv count");
    for (uint64_t i = 0; i < nkv && c.ok; i++) {
        const std::string k = c.str(MAX_KEY);
        const uint32_t t = c.get<uint32_t>();
        const uint8_t* vp = c.p;
        const std::string v = read_value(c, t);
        if (!c.ok) break;
        if (t == 9) {
            uint32_t et;
            uint64_t n;
            memcpy(&et, vp, 4);
            memcpy(&n, vp + 4, 8);
            if (et != 8 && et != 9) F.arr[k] = {et, n, vp + 12};
        }
        if (k == "general.alignment") {
            uint64_t u = 0;
            if (t == 4) memcpy(&u, vp, 8);
            if (t == 4 && u != 0 && !(u & (u - 1)) && u <= (1u << 20)) F.alignment = u;
            else return fail("bad general.alignment");
        }
        F.kv[k] = v;
    }
    std::vector<GgTensor> ts;
    for (uint64_t i = 0; i < nt && c.ok; i++) {
        GgTensor T;
        T.name = c.str(MAX_NAME);
        const uint32_t nd = c.get<uint32_t>();
        if (nd == 0 || nd > 4) c.ok = false;
        for (uint32_t d = 0; d < nd && c.ok; d++) T.ne.push_back(c.get<uint64_t>());
        T.type = c.get<uint32_t>();
        T.offset = c.get<uint64_t>();
        ts.push_back(std::move(T));
    }
    if (!c.ok) return fail("truncated or corrupt header");
    const uint64_t hdr = (uint64_t)(c.p - F.base);
    F.data_off = (hdr + F.alignment - 1) / F.alignment * F.alignment;
    if (F.data_off > F.size) return fail("data section starts past the file end");
    const uint64_t room = F.size - F.data_off;
    for (auto& T : ts) {
        if (T.offset % F.alignment) return fail("tensor " + T.name + ": offset not aligned");
        int bw, bb;
        gg_type_block(T.type, &bw, &bb);
        uint64_t n = 1;
        for (auto x : T.ne)
            if (x == 0 || __builtin_mul_overflow(n, x, &n)) return fail("tensor " + T.name + ": bad dims");
        if (!bw) continue;
        if (T.ne[0] % bw) return fail("tensor " + T.name + ": row not whole blocks");
        uint64_t nbytes;
        if (__builtin_mul_overflow(n / bw, (uint64_t)bb, &nbytes)) return fail("tensor " + T.name + ": size overflow");
        if (T.offset > room || nbytes > room - T.offset) return fail("tensor " + T.name + " ends past the file end");
        T.nbytes = nbytes;
        T.sized = true;
        T.data = F.base + F.data_off + T.offset;
    }
    std::set<std::string> here;
    for (auto& T : ts)
        if (!here.insert(T.name).second) return fail("tensor " + T.name + " twice in the file");
    for (auto& T : ts)
        if (idx_.count(T.name)) return fail("tensor " + T.name + " duplicated across files");
    f_.push_back(std::move(F));
    for (auto& T : ts) {
        idx_[T.name] = t_.size();
        t_.push_back(std::move(T));
    }
    return true;
}

const GgTensor* GgufModel::find(const std::string& name) const {
    auto it = idx_.find(name);
    return it == idx_.end() ? nullptr : &t_[it->second];
}

bool GgufModel::dims2(const GgTensor* t, uint64_t* rows, uint64_t* cols) const {
    if (!t || t->ne.size() != 2) return false;
    *rows = t->ne[1];
    *cols = t->ne[0];
    return true;
}

bool GgufModel::kv(const std::string& key, std::string* v) const {
    for (const auto& f : f_) {
        auto it = f.kv.find(key);
        if (it != f.kv.end()) { if (v) *v = it->second; return true; }
    }
    return false;
}
bool GgufModel::kv_u64(const std::string& key, uint64_t* v) const {
    std::string s;
    if (!kv(key, &s)) return false;
    *v = strtoull(s.c_str(), nullptr, 10);
    return true;
}
bool GgufModel::kv_f32(const std::string& key, float* v) const {
    std::string s;
    if (!kv(key, &s)) return false;
    *v = strtof(s.c_str(), nullptr);
    return true;
}
template <class T>
static bool arr_get(const std::vector<GgFile>& fs, const std::string& key, std::vector<T>* v) {
    for (const auto& f : fs) {
        auto it = f.arr.find(key);
        if (it == f.arr.end()) continue;
        const GgFile::Arr& a = it->second;
        v->resize(a.n);
        for (uint64_t i = 0; i < a.n; i++) {
            const uint8_t* p = a.data + i * scalar_size(a.et);
            T x = 0;
            switch (a.et) {
                case 0: x = (T)*(const uint8_t*)p; break;
                case 1: x = (T)*(const int8_t*)p; break;
                case 2: { uint16_t y; memcpy(&y, p, 2); x = (T)y; } break;
                case 3: { int16_t y; memcpy(&y, p, 2); x = (T)y; } break;
                case 4: { uint32_t y; memcpy(&y, p, 4); x = (T)y; } break;
                case 5: { int32_t y; memcpy(&y, p, 4); x = (T)y; } break;
                case 6: { float y; memcpy(&y, p, 4); x = (T)y; } break;
                case 7: x = (T)*(const uint8_t*)p; break;
                case 10: { uint64_t y; memcpy(&y, p, 8); x = (T)y; } break;
                case 11: { int64_t y; memcpy(&y, p, 8); x = (T)y; } break;
                case 12: { double y; memcpy(&y, p, 8); x = (T)y; } break;
                default: return false;
            }
            (*v)[i] = x;
        }
        return true;
    }
    return false;
}
bool GgufModel::arr_i64(const std::string& key, std::vector<int64_t>* v) const { return arr_get(f_, key, v); }
bool GgufModel::arr_bool(const std::string& key, std::vector<int>* v) const {
    std::vector<int64_t> tmp;
    if (!arr_i64(key, &tmp)) return false;
    v->resize(tmp.size());
    for (size_t i = 0; i < tmp.size(); i++) (*v)[i] = (int)tmp[i];
    return true;
}

}  // namespace glimmer