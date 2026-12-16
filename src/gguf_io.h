#pragma once

// Minimal standalone GGUF reader/writer.
//
// The quantizer only ever changes tensor types, sizes and offsets; all
// key/value metadata is passed through untouched. So the reader parses the
// KV section just far enough to skip over it (and to pick up
// "general.alignment"), keeps the raw KV bytes for verbatim copy into the
// output file, and fully parses only the tensor-info section.

#include "kernels/qz_quant.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace qz {

constexpr uint32_t GGUF_MAGIC             = 0x46554747; // "GGUF" little-endian
constexpr size_t   GGUF_DEFAULT_ALIGNMENT = 32;

// on-disk encoding of the tensor data when it differs from the in-memory
// tensor type. GGUF data is always native; safetensors dtypes without a
// equivalent are converted right after reading (see convert_storage_in_place
// in safetensors_io.h).
enum class storage_kind : uint8_t {
    native = 0, // bytes on disk are already in `type`
    f8_e4m3,    // 1 byte/element on disk -> f16 in memory
    f8_e5m2,    // 1 byte/element on disk -> f16 in memory
    f64,        // 8 bytes/element on disk -> f32 in memory
    i64,        // 8 bytes/element on disk -> i32 in memory
};

struct gguf_tensor_info {
    std::string  name;
    uint32_t     n_dims = 1; // 0 for a scalar: one element, no dimensions on disk
    int64_t      ne[QZ_MAX_DIMS] = { 1, 1, 1, 1, 1, 1, 1, 1 }; // ne[d] is 1 for d >= n_dims
    qz_type    type     = QZ_TYPE_F32;
    uint64_t     offset   = 0; // relative to the start of the data section
    uint32_t     file_idx = 0; // which gguf_file::data_paths entry holds the data
    storage_kind storage  = storage_kind::native;

    int64_t n_elements() const {
        return ne[0] * nrows();
    }
    // every dimension but the innermost one
    int64_t nrows() const {
        int64_t n = 1;
        for (int d = 1; d < QZ_MAX_DIMS; ++d) {
            n *= ne[d];
        }
        return n;
    }
    // size of the tensor data in bytes (in memory, i.e. as `type`);
    // 0 if the type is unknown/removed
    size_t nbytes() const;
    // size of the tensor data as stored on disk (== nbytes() for native)
    size_t storage_nbytes() const;
};

struct gguf_kv {
    std::string          key;
    std::vector<uint8_t> bytes; // the whole entry as stored: key, type, value
};

struct gguf_file {
    uint32_t version   = 3;
    size_t   alignment = GGUF_DEFAULT_ALIGNMENT;

    // the KV section, one entry per key. Each entry keeps its raw on-disk
    // bytes (key, value type, value), so metadata the quantizer does not
    // understand is copied verbatim; entries can still be dropped or appended.
    std::vector<gguf_kv>          kvs;
    std::vector<gguf_tensor_info> tensors;

    // files holding the tensor data, indexed by gguf_tensor_info::file_idx.
    // a single file for GGUF; multi-part safetensors inputs have one entry
    // per part.
    std::vector<std::string> data_paths;

    uint64_t data_offset = 0; // file offset of the data section, added to
                              // every tensor offset (0 for safetensors, where
                              // tensor offsets are absolute per part)
};

// parse the header/KV/tensor-info sections of a GGUF file.
// returns false and sets `error` on failure.
bool gguf_read_meta(const char * path, gguf_file & out, std::string & error);

// --------------------------------------------------------------------------
// integer weights
//
// The plain integer tensor types (i8/i16/i32/i64) carry no scale in their
// data: an f16 weight cast straight to i8 is all zeros. A weight stored as an
// integer type therefore keeps a symmetric per-row scale in the metadata,
//
//     int_scale.<tensor name> = [f32; nrows]   (or a single f32 for the tensor)
//
// and decodes as value = int * scale[row]. The quantizer writes the key when it
// converts a tensor to an integer type, applies it when it reads one back, and
// drops it when the tensor leaves the integer types. An integer tensor without
// the key is what it always was: raw integers (token tables, indices).
// --------------------------------------------------------------------------

bool        is_integer_type(qz_type type);
std::string int_scale_key(const std::string & tensor_name);

// --------------------------------------------------------------------------
// rotated weights (ComfyUI "ConvRot")
//
// A ConvRot weight is stored in a rotated input basis: W = W_stored * R, with
// R a block-diagonal Hadamard-like rotation over groups of `g` input features
// (g = 4^k, 4..256). It quantizes better that way; whoever computes with the
// stored weight rotates the layer's input first. A tensor kept in that form
// carries
//
//     convrot.<tensor name> = uint32 g
//
// The quantizer writes the key when it copies such a weight as it is, and
// rotates the weight back (and drops the key) when it converts it to any
// other type, so that the result is an ordinary weight.
// --------------------------------------------------------------------------

std::string convrot_key(const std::string & tensor_name);
bool        convrot_group_ok(int64_t group, int64_t n_per_row);
// rows of `n_per_row` values, each group of `group` rotated back in place
void        convrot_unrotate_rows(float * x, int64_t nrows, int64_t n_per_row, int group);

void gguf_kv_set_u32(gguf_file & f, const std::string & key, uint32_t v);
// read `key` as an unsigned integer scalar; false if absent or not one
bool gguf_kv_get_u32(const gguf_file & f, const std::string & key, uint32_t & out);

// index of `key` in f.kvs, or -1
int  gguf_kv_find(const gguf_file & f, const std::string & key);
void gguf_kv_remove(gguf_file & f, const std::string & key);
// replace or append `key` as a FLOAT32 array (a scalar FLOAT32 when n == 1)
void gguf_kv_set_f32_array(gguf_file & f, const std::string & key, const float * v, size_t n);
// read `key` as floats; accepts a FLOAT32/FLOAT64 scalar or array. false if absent or another type.
bool gguf_kv_get_f32_array(const gguf_file & f, const std::string & key, std::vector<float> & out);

// write header + KV entries + tensor infos + padding, leaving the file
// positioned at the start of the data section. `tensors` must carry the final
// (output) types and offsets. returns false and sets `error` on failure.
bool gguf_write_meta(FILE * f, const gguf_file & in, const std::vector<gguf_tensor_info> & tensors,
                     std::string & error);

// 64-bit-safe seek + short-transfer-safe read/write helpers (shared with the
// tensor-data streaming loop in quantize.cpp)
bool seek64(FILE * f, int64_t offset);
int64_t tell64(FILE * f);
bool read_exact(FILE * f, void * buf, size_t n);
bool write_exact(FILE * f, const void * buf, size_t n);
bool write_zero_padding(FILE * f, size_t nbytes, size_t alignment);

inline size_t align_up(size_t offset, size_t alignment) {
    return (offset + alignment - 1) / alignment * alignment;
}

} // namespace qz
