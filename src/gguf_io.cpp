#if !defined(_WIN32) && !defined(_FILE_OFFSET_BITS)
#  define _FILE_OFFSET_BITS 64
#endif

#include "gguf_io.h"

#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>

#if !defined(_WIN32)
#  include <sys/types.h>
#endif

namespace qz {

static_assert(sizeof(float) == 4, "gguf requires 32-bit floats");

// GGUF metadata value types (part of the file format)
enum gguf_kv_type : uint32_t {
    GGUF_KV_UINT8   = 0,
    GGUF_KV_INT8    = 1,
    GGUF_KV_UINT16  = 2,
    GGUF_KV_INT16   = 3,
    GGUF_KV_UINT32  = 4,
    GGUF_KV_INT32   = 5,
    GGUF_KV_FLOAT32 = 6,
    GGUF_KV_BOOL    = 7,
    GGUF_KV_STRING  = 8,
    GGUF_KV_ARRAY   = 9,
    GGUF_KV_UINT64  = 10,
    GGUF_KV_INT64   = 11,
    GGUF_KV_FLOAT64 = 12,
};

bool seek64(FILE * f, int64_t offset) {
#if defined(_WIN32)
    return _fseeki64(f, offset, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t) offset, SEEK_SET) == 0;
#endif
}

int64_t tell64(FILE * f) {
#if defined(_WIN32)
    return _ftelli64(f);
#else
    return (int64_t) ftello(f);
#endif
}

// fread()/fwrite() may legally transfer fewer bytes than requested in a single
// call for reasons other than EOF/error (observed on Windows for large single
// transfers - antivirus/cloud-filter drivers, network/exFAT volumes, etc.).
bool read_exact(FILE * f, void * buf, size_t n) {
    size_t done = 0;
    while (done < n) {
        size_t chunk = fread((char *) buf + done, 1, n - done, f);
        if (chunk == 0) {
            return false; // real EOF or error
        }
        done += chunk;
    }
    return true;
}

bool write_exact(FILE * f, const void * buf, size_t n) {
    size_t done = 0;
    while (done < n) {
        size_t chunk = fwrite((const char *) buf + done, 1, n - done, f);
        if (chunk == 0) {
            return false;
        }
        done += chunk;
    }
    return true;
}

bool write_zero_padding(FILE * f, size_t nbytes, size_t alignment) {
    static const char zeros[256] = { 0 };
    size_t pad = align_up(nbytes, alignment) - nbytes;
    while (pad > 0) {
        size_t chunk = pad < sizeof(zeros) ? pad : sizeof(zeros);
        if (!write_exact(f, zeros, chunk)) {
            return false;
        }
        pad -= chunk;
    }
    return true;
}

size_t gguf_tensor_info::nbytes() const {
    if (qz_type_name(type) == nullptr) {
        return 0; // removed/unknown type id
    }
    const int64_t blck = qz_blck_size(type);
    if (blck <= 0 || ne[0] % blck != 0) {
        return 0;
    }
    return qz_row_size(type, ne[0]) * (size_t) nrows();
}

size_t gguf_tensor_info::storage_nbytes() const {
    switch (storage) {
        case storage_kind::f8_e4m3:
        case storage_kind::f8_e5m2: return (size_t) n_elements();     // 1 byte/element
        case storage_kind::f64:
        case storage_kind::i64:     return (size_t) n_elements() * 8; // 8 bytes/element
        case storage_kind::native:  break;
    }
    return nbytes();
}

namespace {

struct reader {
    FILE *        f;
    std::string & error;
    bool          ok = true;

    bool fail(const std::string & msg) {
        if (ok) { // keep the first error
            error = msg;
            ok    = false;
        }
        return false;
    }

    template <typename T>
    bool read(T & out) {
        if (!ok) {
            return false;
        }
        if (!read_exact(f, &out, sizeof(out))) {
            return fail("unexpected end of file");
        }
        return true;
    }

    bool read_str(std::string & out, const char * what) {
        uint64_t len = 0;
        if (!read(len)) {
            return false;
        }
        if (len > (uint64_t) 1 << 31) {
            return fail(std::string("implausible ") + what + " length (corrupt file?)");
        }
        out.resize((size_t) len);
        if (len > 0 && !read_exact(f, &out[0], (size_t) len)) {
            return fail("unexpected end of file");
        }
        return true;
    }

    bool skip(uint64_t n) {
        if (!ok) {
            return false;
        }
        if (!seek64(f, tell64(f) + (int64_t) n)) {
            return fail("unexpected end of file");
        }
        return true;
    }
};

size_t kv_scalar_size(uint32_t type) {
    switch (type) {
        case GGUF_KV_UINT8:
        case GGUF_KV_INT8:
        case GGUF_KV_BOOL:    return 1;
        case GGUF_KV_UINT16:
        case GGUF_KV_INT16:   return 2;
        case GGUF_KV_UINT32:
        case GGUF_KV_INT32:
        case GGUF_KV_FLOAT32: return 4;
        case GGUF_KV_UINT64:
        case GGUF_KV_INT64:
        case GGUF_KV_FLOAT64: return 8;
        default:              return 0; // string/array/invalid
    }
}

} // namespace

bool gguf_read_meta(const char * path, gguf_file & out, std::string & error) {
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        error = "failed to open file";
        return false;
    }

    reader r{ f, error };

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;

    r.read(magic);
    if (r.ok && magic != GGUF_MAGIC) {
        r.fail("not a GGUF file (bad magic)");
    }
    r.read(version);
    if (r.ok && (version < 2 || version > 3)) {
        r.fail("unsupported GGUF version " + std::to_string(version) +
               (version == 1 ? " (version 1 files are obsolete)" : ""));
    }
    uint64_t n_kv = 0;
    r.read(n_tensors);
    r.read(n_kv);
    if (r.ok && (n_tensors > (uint64_t) 1 << 24 || n_kv > (uint64_t) 1 << 24)) {
        r.fail("implausible tensor/kv count (corrupt file?)");
    }
    out.version = version;

    // ------------------------------------------------------------------
    // KV section: skip through it, extracting only general.alignment and
    // noting where each entry starts and ends so it can be kept as raw bytes
    // ------------------------------------------------------------------
    const int64_t kv_start = r.ok ? tell64(f) : 0;

    struct kv_span {
        std::string key;
        int64_t     begin;
        int64_t     end;
    };
    std::vector<kv_span> spans;
    spans.reserve(r.ok ? (size_t) n_kv : 0);

    for (uint64_t i = 0; r.ok && i < n_kv; ++i) {
        const int64_t entry_start = tell64(f);
        std::string key;
        uint32_t    vtype = 0;
        if (!r.read_str(key, "key") || !r.read(vtype)) {
            break;
        }

        uint64_t alignment_value  = 0;
        bool     alignment_valid  = false;

        if (vtype == GGUF_KV_STRING) {
            std::string dummy;
            r.read_str(dummy, "string value");
        } else if (vtype == GGUF_KV_ARRAY) {
            uint32_t etype = 0;
            uint64_t n     = 0;
            if (!r.read(etype) || !r.read(n)) {
                break;
            }
            if (n > (uint64_t) 1 << 32) {
                r.fail("implausible array length for key '" + key + "' (corrupt file?)");
            } else if (etype == GGUF_KV_STRING) {
                for (uint64_t j = 0; r.ok && j < n; ++j) {
                    std::string dummy;
                    r.read_str(dummy, "string array element");
                }
            } else if (etype == GGUF_KV_ARRAY) {
                r.fail("arrays of arrays are not supported");
            } else {
                size_t esize = kv_scalar_size(etype);
                if (esize == 0) {
                    r.fail("invalid array element type " + std::to_string(etype) + " for key '" + key + "'");
                } else {
                    r.skip(n * esize);
                }
            }
        } else {
            size_t vsize = kv_scalar_size(vtype);
            if (vsize == 0) {
                r.fail("invalid value type " + std::to_string(vtype) + " for key '" + key + "'");
            } else {
                uint64_t raw = 0;
                if (read_exact(f, &raw, vsize)) { // little-endian: low bytes first
                    alignment_value = raw;
                    alignment_valid = vtype == GGUF_KV_UINT32 || vtype == GGUF_KV_UINT64 ||
                                      vtype == GGUF_KV_INT32  || vtype == GGUF_KV_INT64;
                } else {
                    r.fail("unexpected end of file");
                }
            }
        }

        if (r.ok && key == "general.alignment") {
            if (alignment_valid && alignment_value > 0 && (alignment_value & (alignment_value - 1)) == 0) {
                out.alignment = (size_t) alignment_value;
            } else {
                r.fail("invalid general.alignment (must be an integer power of 2)");
            }
        }

        if (r.ok) {
            spans.push_back({ std::move(key), entry_start, tell64(f) });
        }
    }

    // stash the raw bytes of every entry for verbatim copy into the output file
    const int64_t kv_end = r.ok ? tell64(f) : 0;
    out.kvs.clear();
    if (r.ok) {
        std::vector<uint8_t> kv_bytes((size_t) (kv_end - kv_start));
        if (!seek64(f, kv_start) || !read_exact(f, kv_bytes.data(), kv_bytes.size()) ||
            !seek64(f, kv_end)) {
            r.fail("failed to re-read KV section");
        } else {
            out.kvs.reserve(spans.size());
            for (kv_span & sp : spans) {
                gguf_kv kv;
                kv.key = std::move(sp.key);
                kv.bytes.assign(kv_bytes.begin() + (sp.begin - kv_start), kv_bytes.begin() + (sp.end - kv_start));
                out.kvs.push_back(std::move(kv));
            }
        }
    }

    // ------------------------------------------------------------------
    // tensor infos
    // ------------------------------------------------------------------
    out.tensors.clear();
    out.tensors.reserve(r.ok ? (size_t) n_tensors : 0);

    for (uint64_t i = 0; r.ok && i < n_tensors; ++i) {
        gguf_tensor_info info;
        if (!r.read_str(info.name, "tensor name")) {
            break;
        }
        if (!r.read(info.n_dims)) {
            break;
        }
        // n_dims == 0 is a scalar (a torch 0-dim buffer written as it is): one
        // element, ne[] left at its all-ones default, and written back with
        // no dimensions so the file keeps its shape.
        if (info.n_dims > QZ_MAX_DIMS) {
            r.fail("tensor '" + info.name + "' has unsupported number of dimensions (" +
                   std::to_string(info.n_dims) + ")");
            break;
        }
        uint64_t n_elems = 1;
        for (uint32_t d = 0; r.ok && d < info.n_dims; ++d) {
            uint64_t ne = 0;
            r.read(ne);
            if (ne > (uint64_t) INT64_MAX || (ne != 0 && n_elems > (uint64_t) INT64_MAX / ne)) {
                r.fail("tensor '" + info.name + "' has an implausibly large shape");
                break;
            }
            n_elems *= ne;
            info.ne[d] = (int64_t) ne;
        }
        uint32_t type = 0;
        r.read(type);
        r.read(info.offset);
        if (!r.ok) {
            break;
        }
        if (type >= QZ_TYPE_COUNT || qz_type_name((qz_type) type) == nullptr) {
            r.fail("tensor '" + info.name + "' has unknown/removed type id " + std::to_string(type));
            break;
        }
        info.type = (qz_type) type;
        if (info.nbytes() == 0 && info.n_elements() != 0) {
            r.fail("tensor '" + info.name + "' has a row size that is not a multiple of its type's block size");
            break;
        }
        out.tensors.push_back(std::move(info));
    }

    if (r.ok) {
        out.data_offset = align_up((size_t) tell64(f), out.alignment);
        out.data_paths  = { path };
    }

    fclose(f);
    return r.ok;
}

bool gguf_write_meta(FILE * f, const gguf_file & in, const std::vector<gguf_tensor_info> & tensors,
                     std::string & error) {
    bool ok = true;

    auto w = [&](const void * buf, size_t n) {
        if (ok && !write_exact(f, buf, n)) {
            error = "write failed";
            ok    = false;
        }
    };
    auto w32 = [&](uint32_t v) { w(&v, sizeof(v)); };
    auto w64 = [&](uint64_t v) { w(&v, sizeof(v)); };

    w32(GGUF_MAGIC);
    w32(in.version);
    w64((uint64_t) tensors.size());
    w64((uint64_t) in.kvs.size());
    for (const gguf_kv & kv : in.kvs) {
        w(kv.bytes.data(), kv.bytes.size());
    }

    for (const gguf_tensor_info & t : tensors) {
        w64((uint64_t) t.name.size());
        w(t.name.data(), t.name.size());
        w32(t.n_dims);
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            w64((uint64_t) t.ne[d]);
        }
        w32((uint32_t) t.type);
        w64(t.offset);
    }

    if (ok) {
        const int64_t pos = tell64(f);
        if (pos < 0 || !write_zero_padding(f, (size_t) pos, in.alignment)) {
            error = "write failed";
            ok    = false;
        }
    }

    return ok;
}

// --------------------------------------------------------------------------
// integer weights: the int_scale.* metadata
// --------------------------------------------------------------------------

bool is_integer_type(qz_type type) {
    return type == QZ_TYPE_I8 || type == QZ_TYPE_I16 || type == QZ_TYPE_I32 || type == QZ_TYPE_I64;
}

std::string int_scale_key(const std::string & tensor_name) {
    return "int_scale." + tensor_name;
}

std::string convrot_key(const std::string & tensor_name) {
    return "convrot." + tensor_name;
}

bool convrot_group_ok(int64_t group, int64_t n_per_row) {
    int64_t rest = group;
    while (rest > 1 && rest % 4 == 0) {
        rest /= 4;
    }
    return group >= 4 && group <= 256 && rest == 1 && n_per_row % group == 0;
}

// R is the Kronecker power of
//   [ 1  1  1 -1]
//   [ 1  1 -1  1] / 2
//   [ 1 -1  1  1]
//   [-1  1  1  1]
// which is symmetric and its own inverse, so W = W_stored * R is the same
// butterfly the runtime applies to a layer's input, run over each weight row.
void convrot_unrotate_rows(float * x, int64_t nrows, int64_t n_per_row, int group) {
    const float norm = 1.0f / std::sqrt((float) group);
    for (int64_t r = 0; r < nrows; ++r) {
        float * row = x + r * n_per_row;
        for (int64_t g0 = 0; g0 < n_per_row; g0 += group) {
            float * v = row + g0;
            for (int stride = 1; stride < group; stride *= 4) {
                for (int base = 0; base < group; base += 4 * stride) {
                    for (int j = 0; j < stride; ++j) {
                        const int   i = base + j;
                        const float a = v[i], b = v[i + stride], c = v[i + 2 * stride], d = v[i + 3 * stride];
                        v[i]              = a + b + c - d;
                        v[i + stride]     = a + b - c + d;
                        v[i + 2 * stride] = a - b + c + d;
                        v[i + 3 * stride] = -a + b + c + d;
                    }
                }
            }
            for (int i = 0; i < group; ++i) {
                v[i] *= norm;
            }
        }
    }
}

int gguf_kv_find(const gguf_file & f, const std::string & key) {
    for (size_t i = 0; i < f.kvs.size(); ++i) {
        if (f.kvs[i].key == key) {
            return (int) i;
        }
    }
    return -1;
}

void gguf_kv_remove(gguf_file & f, const std::string & key) {
    for (size_t i = 0; i < f.kvs.size();) {
        if (f.kvs[i].key == key) {
            f.kvs.erase(f.kvs.begin() + (ptrdiff_t) i);
        } else {
            ++i;
        }
    }
}

namespace {

void put_bytes(std::vector<uint8_t> & out, const void * p, size_t n) {
    out.insert(out.end(), (const uint8_t *) p, (const uint8_t *) p + n);
}

template <typename T>
void put(std::vector<uint8_t> & out, T v) {
    put_bytes(out, &v, sizeof(v));
}

// a bounds-checked cursor over one entry's raw bytes
struct kv_cursor {
    const std::vector<uint8_t> & b;
    size_t                       pos = 0;

    bool take(void * dst, size_t n) {
        if (n > b.size() - pos) {
            return false;
        }
        memcpy(dst, b.data() + pos, n);
        pos += n;
        return true;
    }
    template <typename T>
    bool take(T & v) {
        return take(&v, sizeof(v));
    }
};

// read `n` scalars of `etype` as floats; only the float types qualify
bool take_floats(kv_cursor & c, uint32_t etype, uint64_t n, std::vector<float> & out) {
    if (etype != GGUF_KV_FLOAT32 && etype != GGUF_KV_FLOAT64) {
        return false;
    }
    if (n > (uint64_t) 1 << 32) {
        return false;
    }
    out.resize((size_t) n);
    for (uint64_t i = 0; i < n; ++i) {
        if (etype == GGUF_KV_FLOAT32) {
            float v;
            if (!c.take(v)) {
                return false;
            }
            out[(size_t) i] = v;
        } else {
            double v;
            if (!c.take(v)) {
                return false;
            }
            out[(size_t) i] = (float) v;
        }
    }
    return true;
}

} // namespace

void gguf_kv_set_f32_array(gguf_file & f, const std::string & key, const float * v, size_t n) {
    gguf_kv kv;
    kv.key = key;
    put<uint64_t>(kv.bytes, key.size());
    put_bytes(kv.bytes, key.data(), key.size());
    if (n == 1) {
        put<uint32_t>(kv.bytes, GGUF_KV_FLOAT32);
        put<float>(kv.bytes, v[0]);
    } else {
        put<uint32_t>(kv.bytes, GGUF_KV_ARRAY);
        put<uint32_t>(kv.bytes, GGUF_KV_FLOAT32);
        put<uint64_t>(kv.bytes, n);
        put_bytes(kv.bytes, v, n * sizeof(float));
    }

    const int idx = gguf_kv_find(f, key);
    if (idx >= 0) {
        f.kvs[(size_t) idx] = std::move(kv);
    } else {
        f.kvs.push_back(std::move(kv));
    }
}

void gguf_kv_set_u32(gguf_file & f, const std::string & key, uint32_t v) {
    gguf_kv kv;
    kv.key = key;
    put<uint64_t>(kv.bytes, key.size());
    put_bytes(kv.bytes, key.data(), key.size());
    put<uint32_t>(kv.bytes, GGUF_KV_UINT32);
    put<uint32_t>(kv.bytes, v);

    const int idx = gguf_kv_find(f, key);
    if (idx >= 0) {
        f.kvs[(size_t) idx] = std::move(kv);
    } else {
        f.kvs.push_back(std::move(kv));
    }
}

bool gguf_kv_get_u32(const gguf_file & f, const std::string & key, uint32_t & out) {
    const int idx = gguf_kv_find(f, key);
    if (idx < 0) {
        return false;
    }
    kv_cursor c{ f.kvs[(size_t) idx].bytes };
    uint64_t  key_len = 0;
    if (!c.take(key_len) || key_len > c.b.size() - c.pos) {
        return false;
    }
    c.pos += (size_t) key_len;
    uint32_t vtype = 0;
    if (!c.take(vtype)) {
        return false;
    }
    switch (vtype) {
        case GGUF_KV_UINT8:  { uint8_t v;  if (!c.take(v)) return false; out = v; return true; }
        case GGUF_KV_UINT16: { uint16_t v; if (!c.take(v)) return false; out = v; return true; }
        case GGUF_KV_UINT32: { uint32_t v; if (!c.take(v)) return false; out = v; return true; }
        case GGUF_KV_INT32:  { int32_t v;  if (!c.take(v) || v < 0) return false; out = (uint32_t) v; return true; }
        case GGUF_KV_UINT64: { uint64_t v; if (!c.take(v) || v > UINT32_MAX) return false; out = (uint32_t) v; return true; }
        default:             return false;
    }
}

bool gguf_kv_get_f32_array(const gguf_file & f, const std::string & key, std::vector<float> & out) {
    out.clear();
    const int idx = gguf_kv_find(f, key);
    if (idx < 0) {
        return false;
    }

    kv_cursor c{ f.kvs[(size_t) idx].bytes };
    uint64_t  key_len = 0;
    if (!c.take(key_len) || key_len > c.b.size() - c.pos) {
        return false;
    }
    c.pos += (size_t) key_len;

    uint32_t vtype = 0;
    if (!c.take(vtype)) {
        return false;
    }
    if (vtype == GGUF_KV_ARRAY) {
        uint32_t etype = 0;
        uint64_t n     = 0;
        if (!c.take(etype) || !c.take(n)) {
            return false;
        }
        return take_floats(c, etype, n, out);
    }
    return take_floats(c, vtype, 1, out);
}

} // namespace qz
