#if !defined(_WIN32) && !defined(_FILE_OFFSET_BITS)
#  define _FILE_OFFSET_BITS 64
#endif

#include "quantize.h"

#include "device.h"
#include "gguf_io.h"
#include "kernels/qz_quant.h"
#include "safetensors_io.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

gqz_log_callback g_log_cb        = nullptr;
void *           g_log_user_data = nullptr;

void log_msg(gqz_log_level level, const char * fmt, ...) {
    char buf[2048];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);

    if (g_log_cb) {
        g_log_cb(level, buf, g_log_user_data);
        return;
    }
    const char * prefix = level == GQZ_LOG_ERROR ? "error:" : level == GQZ_LOG_WARN ? "warning:" : " ";
    if (strlen(buf) >= 7 && buf[0] == '[' && buf[4] == '%' && buf[5] == ']' && buf[6] == ' ') {
        fprintf(stderr, "%.6s %s %s\n", buf, prefix, buf + 7);
    } else {
        fprintf(stderr, "%s %s\n", prefix, buf);
    }
}

#define LOG_INFO(...)  log_msg(GQZ_LOG_INFO, __VA_ARGS__)
#define LOG_WARN(...)  log_msg(GQZ_LOG_WARN, __VA_ARGS__)
#define LOG_ERROR(...) log_msg(GQZ_LOG_ERROR, __VA_ARGS__)

std::string to_lower(const std::string & s) {
    std::string r = s;
    std::transform(r.begin(), r.end(), r.begin(), [](unsigned char c) { return std::tolower(c); });
    return r;
}

std::string trim(const std::string & s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) {
        return "";
    }
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= s.size()) {
        size_t pos = s.find(sep, start);
        if (pos == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

qz_type parse_type(const std::string & name_in) {
    std::string name = to_lower(trim(name_in));
    if (name.empty()) {
        return QZ_TYPE_COUNT;
    }
    for (int i = 0; i < QZ_TYPE_COUNT; ++i) {
        qz_type    t  = (qz_type) i;
        const char * tn = qz_type_name(t);
        if (tn != nullptr && to_lower(tn) == name) {
            return t;
        }
    }
    return QZ_TYPE_COUNT;
}

// best-effort: can we dequantize (to_float) this source type at all?
bool can_dequantize(qz_type t) {
    float dummy_out[1];
    if (t == QZ_TYPE_F32) {
        return true;
    }
    // probe with a zero-length run: qz_dequantize only dispatches on the type
    return qz_dequantize(t, dummy_out, dummy_out, 0);
}

struct TensorRule {
    std::string pattern_str;
    std::regex  pattern;
    qz_type   type;
};

std::vector<TensorRule> parse_tensor_type_rules(const std::string & rules_str) {
    std::vector<TensorRule> rules;
    for (const std::string & item : split(rules_str, ',')) {
        std::string trimmed = trim(item);
        if (trimmed.empty()) {
            continue;
        }
        size_t eq = trimmed.find('=');
        if (eq == std::string::npos || eq == 0 || eq == trimmed.size() - 1) {
            LOG_WARN("ignoring malformed --tensor-type-rules entry '%s'", trimmed.c_str());
            continue;
        }
        std::string pattern_str = trimmed.substr(0, eq);
        std::string type_str    = trimmed.substr(eq + 1);
        qz_type   type        = parse_type(type_str);
        if (type == QZ_TYPE_COUNT || !qz_is_quantize_target(type)) {
            LOG_WARN("ignoring --tensor-type-rules entry with unknown type '%s'", type_str.c_str());
            continue;
        }
        try {
            TensorRule rule;
            rule.pattern_str = pattern_str;
            rule.pattern     = std::regex(pattern_str);
            rule.type        = type;
            rules.push_back(std::move(rule));
        } catch (const std::regex_error & e) {
            LOG_WARN("ignoring --tensor-type-rules entry with invalid regex '%s': %s", pattern_str.c_str(), e.what());
        }
    }
    return rules;
}

// --------------------------------------------------------------------------
// f8_e4m3 weights
//
// An e4m3 byte is a float with a three-bit mantissa and a range of 2^-9 to
// 448, which is nowhere near where a model's weights sit: stored as they are,
// most of a weight matrix would land in the subnormals. So a weight of this
// type is stored divided by a scale chosen so the largest magnitude is the
// format's largest, and the scale goes into the file as an f32 tensor beside
// it:
//
//     blk.0.attn_q.weight   f8_e4m3 [k, n]
//     blk.0.attn_q.scale    f32     [n]          value = f8 * scale[row]
//
// That is the layout the LLM runtime reads (the weight's name with ".weight"
// replaced by ".scale"), and it applies the scale to the result of the matmul
// the weight is used in. A matrix gets one scale per row - per output channel.
// A tensor of more dimensions gets a single one: it is either a stack of
// expert matrices or the operand of a batched matmul, the runtime wants a
// different shape of scale for each and the name does not say which, and one
// value is the shape both accept. That costs little, because the format's
// precision is relative: a row only loses anything once it is 2^15 below the
// largest.
//
// Nothing but a matmul applies the scale - not an embedding lookup, not a
// convolution, not a norm - and the runtime refuses a file in which an
// f8_e4m3 tensor's scale would go unused. Hence the default below: --type
// f8_e4m3 takes the two- and three-dimensional "*.weight" tensors whose names
// do not say they are something else, and leaves the rest as they are. A
// --tensor-type-rules entry overrides it either way, which is the answer when
// the runtime does refuse a tensor: "<its name>=f16" ahead of the rest.
//
// That is a file in the LLM layout, told by its tensor names ("blk.N.",
// "token_embd"). Any other file - a diffusion model, a VAE, an encoder - goes
// to the diffusion engine, which multiplies the scale back in while it loads
// the weight, whatever the weight is used for. There every tensor of two or
// more dimensions is taken, and the scales are one per slice along the last
// dimension: per row of a matrix, per output channel of a convolution.
//
// Converting away from the type folds the scale back into the values and
// drops the scale tensor.
// --------------------------------------------------------------------------

const double F8_E4M3_MAX = 448.0;

bool ends_with(const std::string & s, const char * suffix) {
    const size_t n = strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

// "<base>.scale" for "<base>.weight"; any other name just gains the suffix
std::string f8_scale_name(const std::string & tensor_name) {
    std::string base = tensor_name;
    if (base.size() > 7 && ends_with(base, ".weight")) {
        base.resize(base.size() - 7);
    }
    return base + ".scale";
}

bool starts_with(const std::string & s, const char * prefix) {
    return s.compare(0, strlen(prefix), prefix) == 0;
}

// a file the LLM runtime reads, by its tensor names
bool f8_is_llm_layout(const qz::gguf_file & in) {
    for (const qz::gguf_tensor_info & t : in.tensors) {
        if (starts_with(t.name, "blk.") || starts_with(t.name, "token_embd.")) {
            return true;
        }
    }
    return false;
}

// how many rows of a tensor share one scale
int64_t f8_rows_per_scale(const qz::gguf_tensor_info & t, bool llm_layout) {
    if (t.n_dims <= 2) {
        return 1;
    }
    return llm_layout ? t.nrows() : t.nrows() / t.ne[t.n_dims - 1];
}

bool f8_default_eligible(const std::string & name, int n_dims, bool llm_layout) {
    if (!llm_layout) {
        return n_dims >= 2 && !ends_with(name, ".scale");
    }
    if (n_dims != 2 && n_dims != 3) {
        return false;
    }
    if (!ends_with(name, ".weight")) {
        return false;
    }
    // what a tensor that looks like a matmul weight is when it is not one
    static const char * const not_matmul[] = {
        "embd", "embed", "token_types", "conv", "norm", "bias", "rel_b", "pos", "_ape", "query", "clip",
    };
    const std::string lower = to_lower(name);
    for (const char * word : not_matmul) {
        if (lower.find(word) != std::string::npos) {
            return false;
        }
    }
    return true;
}

// decide the target type for one tensor; QZ_TYPE_COUNT means "keep original".
// `default_type` may itself be QZ_TYPE_COUNT when --type was not given, in
// which case only rule-matched tensors are converted.
qz_type decide_target_type(const std::string & name, int n_dims, int64_t ne0, qz_type default_type,
                             const std::vector<TensorRule> & rules, bool & explicit_match, bool llm_layout) {
    explicit_match = false;
    qz_type target = default_type;
    for (const TensorRule & rule : rules) {
        if (std::regex_search(name, rule.pattern)) {
            target         = rule.type;
            explicit_match = true;
            break;
        }
    }

    if (explicit_match) {
        return target;
    }

    if (target == QZ_TYPE_COUNT) {
        return QZ_TYPE_COUNT; // no default type: keep original
    }

    // default (--type) path: only touch >=2D tensors when quantizing to a
    // block-quantized type, mirroring llama.cpp/stable-diffusion.cpp convention
    // of leaving 1D norm/bias vectors at full precision unless explicitly overridden.
    // An integer target is a lossy weight format too (one scale per row), so
    // it follows the same convention.
    if ((qz_is_quantized(target) || qz::is_integer_type(target)) &&
        (n_dims < 2 || ne0 % qz_blck_size(target) != 0)) {
        return QZ_TYPE_COUNT; // signal: keep original type
    }
    // f8_e4m3 is a scaled format, and in an LLM file only a matmul applies
    // the scale (see above), so there it goes to what is a matmul weight by
    // its looks.
    if (target == QZ_TYPE_F8_E4M3 && !f8_default_eligible(name, n_dims, llm_layout)) {
        return QZ_TYPE_COUNT;
    }
    return target;
}

// --------------------------------------------------------------------------
// integer weights
//
// value = int * scale[row], scale = absmax(row) / imax. See gguf_io.h.
// --------------------------------------------------------------------------

double int_type_max(qz_type type) {
    switch (type) {
        case QZ_TYPE_I8:  return 127.0;
        case QZ_TYPE_I16: return 32767.0;
        case QZ_TYPE_I32: return 2147483647.0;
        case QZ_TYPE_I64: return 9223372036854775807.0;
        default:          return 0.0;
    }
}

// one scale per row; a zero row gets scale 1 so it decodes to zeros
void compute_int_row_scales(const float * x, int64_t nrows, int64_t n_per_row, qz_type dst_type,
                            std::vector<float> & scales) {
    const double imax = int_type_max(dst_type);
    scales.resize((size_t) nrows);
    for (int64_t r = 0; r < nrows; ++r) {
        const float * row = x + r * n_per_row;
        float absmax = 0.0f;
        for (int64_t i = 0; i < n_per_row; ++i) {
            const float a = std::fabs(row[i]);
            if (a > absmax) {
                absmax = a;
            }
        }
        scales[(size_t) r] = absmax > 0.0f ? (float) (absmax / imax) : 1.0f;
    }
}

float row_scale(const std::vector<float> & scales, int64_t row) {
    return scales.size() == 1 ? scales[0] : scales[(size_t) row];
}

// x[row] *= scale[row], in place: an integer source read back as floats
void apply_int_row_scales(float * x, int64_t row0, int64_t row1, int64_t n_per_row,
                          const std::vector<float> & scales) {
    for (int64_t r = row0; r < row1; ++r) {
        const float  sc  = row_scale(scales, r);
        float *      row = x + r * n_per_row;
        for (int64_t i = 0; i < n_per_row; ++i) {
            row[i] *= sc;
        }
    }
}

template <typename T>
void quantize_rows_int_t(const float * x, T * y, int64_t row0, int64_t row1, int64_t n_per_row,
                         const std::vector<float> & scales, double imax) {
    for (int64_t r = row0; r < row1; ++r) {
        const double  sc  = row_scale(scales, r);
        const double  inv = sc != 0.0 ? 1.0 / sc : 0.0;
        const float * row = x + r * n_per_row;
        T *           out = y + r * n_per_row;
        for (int64_t i = 0; i < n_per_row; ++i) {
            double q = std::nearbyint((double) row[i] * inv);
            if (q > imax) {
                q = imax;
            } else if (q < -imax) {
                q = -imax;
            }
            out[i] = (T) q;
        }
    }
}

void quantize_rows_int(const float * x, void * dst, qz_type dst_type, int64_t row0, int64_t row1,
                       int64_t n_per_row, const std::vector<float> & scales) {
    const double imax = int_type_max(dst_type);
    switch (dst_type) {
        case QZ_TYPE_I8:  quantize_rows_int_t(x, (int8_t *) dst,  row0, row1, n_per_row, scales, imax); break;
        case QZ_TYPE_I16: quantize_rows_int_t(x, (int16_t *) dst, row0, row1, n_per_row, scales, imax); break;
        case QZ_TYPE_I32: quantize_rows_int_t(x, (int32_t *) dst, row0, row1, n_per_row, scales, imax); break;
        case QZ_TYPE_I64: quantize_rows_int_t(x, (int64_t *) dst, row0, row1, n_per_row, scales, imax); break;
        default:          break;
    }
}

// one scale per `rows_per_scale` rows, so that their largest magnitude is the
// format's. `scales` gets one entry per row (the rows of a group repeat
// theirs), or a single entry when one scale covers the tensor.
void compute_f8_row_scales(const float * x, int64_t nrows, int64_t n_per_row, int64_t rows_per_scale,
                           std::vector<float> & scales) {
    const int64_t n_groups = nrows / rows_per_scale;
    const int64_t n_group  = rows_per_scale * n_per_row;
    scales.resize((size_t) (n_groups == 1 ? 1 : nrows));
    for (int64_t g = 0; g < n_groups; ++g) {
        const float * grp = x + g * n_group;
        float absmax = 0.0f;
        for (int64_t i = 0; i < n_group; ++i) {
            const float a = std::fabs(grp[i]);
            if (std::isfinite(a) && a > absmax) {
                absmax = a;
            }
        }
        const float sc = absmax > 0.0f ? (float) (absmax / F8_E4M3_MAX) : 1.0f;
        if (n_groups == 1) {
            scales[0] = sc;
        } else {
            std::fill_n(scales.begin() + (size_t) (g * rows_per_scale), (size_t) rows_per_scale, sc);
        }
    }
}

void quantize_rows_f8(const float * x, uint8_t * y, int64_t row0, int64_t row1, int64_t n_per_row,
                      const std::vector<float> & scales) {
    for (int64_t r = row0; r < row1; ++r) {
        const float   sc  = row_scale(scales, r);
        const float   inv = sc != 0.0f ? 1.0f / sc : 0.0f;
        const float * row = x + r * n_per_row;
        uint8_t *     out = y + r * n_per_row;
        for (int64_t i = 0; i < n_per_row; ++i) {
            out[i] = qz_fp32_to_f8_e4m3(row[i] * inv);
        }
    }
}

class ConverterDispatch {
public:
    ConverterDispatch(std::unique_ptr<qz::device_converter> converter) : converter_(std::move(converter)) {}

    bool enabled() const {
        return converter_ != nullptr;
    }

    const std::string & name() const {
        static const std::string cpu = "cpu";
        return converter_ ? converter_->name() : cpu;
    }

    // returns true if the conversion was done on the accelerator
    bool convert(const float * src, qz_type dst_type, void * dst, int64_t nrows, int64_t n_per_row) {
        if (!converter_ || dst_type == QZ_TYPE_F32) {
            return false;
        }
        if (!converter_->supports(dst_type)) {
            if (unsupported_types_.insert(dst_type).second) {
                LOG_WARN("device %s has no f32 -> %s conversion kernel; using CPU for that type",
                         converter_->name().c_str(), qz_type_name(dst_type));
            }
            return false;
        }
        std::string error;
        if (!converter_->convert(src, dst_type, dst, nrows, n_per_row, error)) {
            if (failed_types_.insert(dst_type).second) {
                LOG_WARN("device %s failed f32 -> %s conversion (%s); using CPU for that type",
                         converter_->name().c_str(), qz_type_name(dst_type), error.c_str());
            }
            return false;
        }
        return true;
    }

private:
    std::unique_ptr<qz::device_converter> converter_;
    std::set<qz_type>                   unsupported_types_;
    std::set<qz_type>                   failed_types_;
};

// convert a single tensor's raw bytes from src_type to dst_type.
//
// `src_scales` are the per-row scales of an integer source (null for raw
// integers and every other type); `dst_scales` must be given for an integer
// destination and are the scales its rows are encoded against. `convrot` is
// the group size of a source stored in ComfyUI's rotated basis (0 = none):
// a converted weight is rotated back, a copied one is left as it is.
void convert_tensor_data(qz_type src_type, const void * src, qz_type dst_type, void * dst, int64_t nrows,
                         int64_t n_per_row, int n_threads, ConverterDispatch & device, bool & used_device,
                         const std::vector<float> * src_scales = nullptr,
                         const std::vector<float> * dst_scales = nullptr, int convrot = 0) {
    used_device = false;
    const size_t dst_row_size = qz_row_size(dst_type, n_per_row);
    const size_t dst_bytes    = dst_row_size * nrows;

    if (src_type == dst_type) {
        memcpy(dst, src, dst_bytes);
        return;
    }

    n_threads = std::max(1, n_threads);

    auto parallel_rows = [&](int64_t total_rows, const std::function<void(int64_t, int64_t)> & fn) {
        int nt = n_threads;
        if ((int64_t) nt > total_rows) {
            nt = (int) std::max<int64_t>(1, total_rows);
        }
        const int64_t rows_per_thread = (total_rows + nt - 1) / nt;
        std::vector<std::thread> pool;
        for (int t = 0; t < nt; ++t) {
            const int64_t row0 = t * rows_per_thread;
            const int64_t row1 = std::min(total_rows, row0 + rows_per_thread);
            if (row0 >= row1) {
                break;
            }
            pool.emplace_back(fn, row0, row1);
        }
        for (auto & th : pool) {
            th.join();
        }
    };

    // 1) dequantize the source to f32 (multi-threaded by rows)
    std::vector<float> f32_buf;
    const float *      f32_src;
    if (src_type == QZ_TYPE_F32 && convrot <= 0) {
        f32_src = (const float *) src;
    } else if (src_type == QZ_TYPE_F32) {
        f32_buf.assign((const float *) src, (const float *) src + nrows * n_per_row);
        parallel_rows(nrows, [&](int64_t row0, int64_t row1) {
            qz::convrot_unrotate_rows(f32_buf.data() + row0 * n_per_row, row1 - row0, n_per_row, convrot);
        });
        f32_src = f32_buf.data();
    } else {
        f32_buf.resize(nrows * n_per_row);
        const size_t src_row_size = qz_row_size(src_type, n_per_row);
        parallel_rows(nrows, [&](int64_t row0, int64_t row1) {
            qz_dequantize(src_type, (const char *) src + row0 * src_row_size, f32_buf.data() + row0 * n_per_row,
                          (row1 - row0) * n_per_row);
            if (src_scales != nullptr && !src_scales->empty()) {
                apply_int_row_scales(f32_buf.data(), row0, row1, n_per_row, *src_scales);
            }
            if (convrot > 0) {
                qz::convrot_unrotate_rows(f32_buf.data() + row0 * n_per_row, row1 - row0, n_per_row, convrot);
            }
        });
        f32_src = f32_buf.data();
    }

    // 2a) an integer destination: round each row against its scale. Never on
    //     the accelerator, whose integer conversion would be the raw cast.
    if (qz::is_integer_type(dst_type)) {
        if (dst_scales == nullptr || dst_scales->empty()) {
            LOG_ERROR("internal: integer target %s without row scales", qz_type_name(dst_type));
            memset(dst, 0, dst_bytes);
            return;
        }
        parallel_rows(nrows, [&](int64_t row0, int64_t row1) {
            quantize_rows_int(f32_src, dst, dst_type, row0, row1, n_per_row, *dst_scales);
        });
        return;
    }

    // 2a') f8_e4m3 against its row scales. Without them (a caller that wants
    //      the raw encoding) it is an ordinary conversion, below.
    if (dst_type == QZ_TYPE_F8_E4M3 && dst_scales != nullptr && !dst_scales->empty()) {
        parallel_rows(nrows, [&](int64_t row0, int64_t row1) {
            quantize_rows_f8(f32_src, (uint8_t *) dst, row0, row1, n_per_row, *dst_scales);
        });
        return;
    }

    // 2b) quantize f32 -> dst, on the accelerator when possible
    if (device.convert(f32_src, dst_type, dst, nrows, n_per_row)) {
        used_device = true;
        return;
    }

    // dummy (uniform) importance matrix: needed by a few quant kernels that
    // require a non-null imatrix, harmless no-op weighting for the rest.
    std::vector<float> imatrix(n_per_row, 1.0f);

    parallel_rows(nrows, [&](int64_t row0, int64_t row1) {
        qz_quantize_chunk(dst_type, f32_src, dst, row0 * n_per_row, row1 - row0, n_per_row, imatrix.data());
    });
}

struct FileCloser {
    FILE * f;
    ~FileCloser() {
        if (f) {
            fclose(f);
        }
    }
};

// true if the file starts with the GGUF magic
bool file_has_gguf_magic(const char * path) {
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    uint32_t magic = 0;
    bool     is_gguf = fread(&magic, 1, sizeof(magic), f) == sizeof(magic) && magic == qz::GGUF_MAGIC;
    fclose(f);
    return is_gguf;
}

// resolve --device: "cpu" (default), "auto", exact device name, or an alias
// like "cuda"/"rocm"/"hip"/"gpu" for the first matching accelerator.
bool resolve_device(const char * requested_in, std::string & resolved) {
    std::string requested = requested_in == nullptr || requested_in[0] == '\0' ? "cpu" : to_lower(trim(requested_in));
    if (requested == "hip" || requested == "hipblas" || requested == "rocm") {
        requested = "rocm";
    }

    const auto & devices = qz::device_list();

    if (requested == "cpu") {
        resolved = "cpu";
        return true;
    }
    if (requested == "auto") {
        // first non-cpu device, if any
        resolved = devices.size() > 1 ? devices[1].name : "cpu";
        return true;
    }

    for (const auto & d : devices) {
        if (to_lower(d.name) == requested) {
            resolved = d.name;
            return true;
        }
    }
    // alias without an index ("cuda" -> "cuda0", "gpu" -> first accelerator)
    for (const auto & d : devices) {
        if (d.name == "cpu") {
            continue;
        }
        if (requested == "gpu" || to_lower(d.name).rfind(requested, 0) == 0) {
            resolved = d.name;
            return true;
        }
    }

    LOG_ERROR("device '%s' is not available in this build", requested_in);
    for (const auto & d : devices) {
        LOG_INFO("available device: %-8s %s", d.name.c_str(), d.description.c_str());
    }
    return false;
}

} // namespace

extern "C" struct gqz_params gqz_default_params(void) {
    gqz_params p;
    memset(&p, 0, sizeof(p));
    p.n_threads = 0;
    p.device    = "cpu";
    return p;
}

extern "C" int gqz_get_device_count(void) {
    return (int) qz::device_list().size();
}

extern "C" const char * gqz_get_device_name(int index) {
    const auto & devices = qz::device_list();
    if (index < 0 || (size_t) index >= devices.size()) {
        return "";
    }
    return devices[index].name.c_str();
}

extern "C" const char * gqz_get_device_description(int index) {
    const auto & devices = qz::device_list();
    if (index < 0 || (size_t) index >= devices.size()) {
        return "";
    }
    return devices[index].description.c_str();
}

extern "C" int gqz_dequantize(int type, const void * src, float * dst, int64_t n) {
    if (type < 0 || type >= (int) QZ_TYPE_COUNT || qz_type_name((qz_type) type) == nullptr) {
        return -1;
    }
    if (n < 0 || (n > 0 && (src == nullptr || dst == nullptr))) {
        return -1;
    }
    if (n % qz_blck_size((qz_type) type) != 0) {
        return -1;
    }
    return qz_dequantize((qz_type) type, src, dst, n) ? 0 : -1;
}

extern "C" int gqz_quantize(const gqz_params * params) {
    if (params == nullptr || params->input_path == nullptr || params->output_path == nullptr) {
        LOG_ERROR("missing required parameter (input/output)");
        return 1;
    }

    if (strcmp(params->input_path, params->output_path) == 0) {
        LOG_ERROR("input and output paths must be different ('%s')", params->input_path);
        return 1;
    }

    g_log_cb        = params->log_cb;
    g_log_user_data = params->log_user_data;

    const bool has_type  = params->default_type != nullptr && params->default_type[0] != '\0';
    const bool has_rules = params->tensor_type_rules != nullptr && params->tensor_type_rules[0] != '\0';

    if (!has_type && !has_rules) {
        LOG_ERROR("nothing to do: provide --type and/or --tensor-type-rules");
        return 1;
    }

    qz_type default_type = QZ_TYPE_COUNT; // COUNT = no default, keep original types
    // --type copy: every tensor keeps its type (a safetensors checkpoint as a
    // GGUF, nothing re-encoded); rules still apply to what they match
    const bool copy_all = has_type && (to_lower(trim(params->default_type)) == "copy" ||
                                       to_lower(trim(params->default_type)) == "keep");
    if (has_type && !copy_all) {
        default_type = parse_type(params->default_type);
        if (default_type == QZ_TYPE_COUNT || !qz_is_quantize_target(default_type)) {
            LOG_ERROR("invalid --type '%s'", params->default_type);
            return 1;
        }
    }

    std::vector<TensorRule> rules;
    if (has_rules) {
        rules = parse_tensor_type_rules(params->tensor_type_rules);
        if (rules.empty() && !has_type) {
            LOG_ERROR("no usable --tensor-type-rules entries and no --type given");
            return 1;
        }
    }

    std::string device_name;
    if (!resolve_device(params->device, device_name)) {
        return 1;
    }

    std::string       device_error;
    ConverterDispatch device(qz::device_open(device_name, device_error));
    if (!device_error.empty()) {
        LOG_ERROR("failed to initialize device '%s': %s", device_name.c_str(), device_error.c_str());
        return 1;
    }
    if (device.enabled()) {
        LOG_INFO("Using accelerator device %s", device_name.c_str());
    }

    int n_threads = params->n_threads;
    if (n_threads <= 0) {
        n_threads = (int) std::thread::hardware_concurrency();
        if (n_threads <= 0) {
            n_threads = 4;
        }
    }

    qz::gguf_file in;
    std::string   error;
    if (file_has_gguf_magic(params->input_path)) {
        if (!qz::gguf_read_meta(params->input_path, in, error)) {
            LOG_ERROR("failed to load gguf file '%s': %s", params->input_path, error.c_str());
            return 1;
        }
    } else if (qz::safetensors_sniff(params->input_path)) {
        std::vector<std::string> warnings;
        if (!qz::safetensors_read_meta(params->input_path, in, warnings, error)) {
            LOG_ERROR("failed to load safetensors file '%s': %s", params->input_path, error.c_str());
            return 1;
        }
        for (const std::string & w : warnings) {
            LOG_WARN("%s", w.c_str());
        }
        if (in.data_paths.size() > 1) {
            LOG_INFO("Merging multi-part safetensors input (%zu parts, %zu tensors)", in.data_paths.size(),
                     in.tensors.size());
        }
        LOG_INFO("Input is a safetensors file; the output GGUF will contain tensor data%s",
                 in.kvs.empty() ? " only (no KV metadata)" : " and the scales of its integer weights");
    } else {
        FILE * probe = fopen(params->input_path, "rb");
        if (probe == nullptr) {
            LOG_ERROR("failed to open input file '%s'", params->input_path);
        } else {
            fclose(probe);
            LOG_ERROR("input file '%s' is neither a GGUF nor a safetensors file", params->input_path);
        }
        return 1;
    }

    // ------------------------------------------------------------------
    // plan: decide the target type of every tensor
    // ------------------------------------------------------------------
    struct TensorPlan {
        const qz::gguf_tensor_info * src;
        qz_type                      dst_type;
        std::vector<float>           src_scales; // int_scale.* of an integer source, or the .scale tensor of an f8 one
        std::vector<float>           dst_scales; // computed for an integer or an f8 destination
        bool                         drop = false; // a .scale tensor folded back into its weight
        int64_t                      f8_rows_per_scale = 1; // an f8 destination: rows that share a scale
        int                          convrot = 0;  // group size of a ConvRot source (convrot.*), 0 = a plain weight
    };

    const bool llm_layout = f8_is_llm_layout(in);

    std::vector<TensorPlan> plans;
    plans.reserve(in.tensors.size());
    size_t n_unrotated = 0, n_kept_rotated = 0;

    for (const qz::gguf_tensor_info & t : in.tensors) {
        bool      explicit_match = false;
        qz_type target = decide_target_type(t.name, (int) t.n_dims, t.ne[0], default_type, rules, explicit_match,
                                             llm_layout);

        if (target == QZ_TYPE_COUNT) {
            target = t.type; // keep original type
        } else if (explicit_match && qz_is_quantized(target) && t.ne[0] % qz_blck_size(target) != 0) {
            LOG_WARN("tensor '%s': row size %lld not divisible by block size of %s, keeping original type %s",
                     t.name.c_str(), (long long) t.ne[0], qz_type_name(target), qz_type_name(t.type));
            target = t.type;
        } else if (target != t.type && !can_dequantize(t.type)) {
            LOG_WARN("tensor '%s': cannot dequantize source type %s, keeping original type", t.name.c_str(),
                     qz_type_name(t.type));
            target = t.type;
        }

        TensorPlan plan;
        plan.src      = &t;
        plan.dst_type = target;
        if (qz::is_integer_type(t.type)) {
            qz::gguf_kv_get_f32_array(in, qz::int_scale_key(t.name), plan.src_scales);
            if (!plan.src_scales.empty() && plan.src_scales.size() != 1 &&
                plan.src_scales.size() != (size_t) t.nrows()) {
                LOG_ERROR("tensor '%s': %s has %zu scales for %lld rows", t.name.c_str(),
                          qz::int_scale_key(t.name).c_str(), plan.src_scales.size(), (long long) t.nrows());
                return 1;
            }
        }
        uint32_t group = 0;
        if (qz::gguf_kv_get_u32(in, qz::convrot_key(t.name), group) && group > 0) {
            if (t.n_dims != 2 || !qz::convrot_group_ok(group, t.ne[0])) {
                LOG_ERROR("tensor '%s': %s = %u does not fit its rows of %lld", t.name.c_str(),
                          qz::convrot_key(t.name).c_str(), group, (long long) t.ne[0]);
                return 1;
            }
            plan.convrot = (int) group;
            if (target != t.type) {
                // converted: rotated back below, an ordinary weight from here on
                qz::gguf_kv_remove(in, qz::convrot_key(t.name));
                n_unrotated++;
            } else {
                n_kept_rotated++;
            }
        }
        plans.push_back(std::move(plan));
    }
    if (n_unrotated > 0) {
        LOG_INFO("%zu ConvRot weight(s) are rotated back to the plain basis as they are converted", n_unrotated);
    }
    if (n_kept_rotated > 0) {
        LOG_INFO("%zu ConvRot weight(s) keep their type and their rotation (convrot.<name>): the gk diffusion "
                 "engine reads them; convert them to another type for a file without rotated weights",
                 n_kept_rotated);
    }

    // ------------------------------------------------------------------
    // f8_e4m3: pair every tensor of the type with its .scale tensor, and
    // decide what happens to both
    // ------------------------------------------------------------------
    {
        std::map<std::string, size_t> by_name;
        for (size_t i = 0; i < in.tensors.size(); ++i) {
            by_name[in.tensors[i].name] = i;
        }

        for (size_t i = 0; i < plans.size(); ++i) {
            const qz::gguf_tensor_info & t = in.tensors[i];
            const auto it = by_name.find(f8_scale_name(t.name));

            if (t.type != QZ_TYPE_F8_E4M3) {
                if (plans[i].dst_type == QZ_TYPE_F8_E4M3 && it != by_name.end()) {
                    LOG_WARN("tensor '%s': the file already has a tensor '%s', which is where its scale would go; "
                             "keeping original type %s", t.name.c_str(), it->first.c_str(), qz_type_name(t.type));
                    plans[i].dst_type = t.type;
                }
                continue;
            }
            if (it == by_name.end()) {
                continue; // stored unscaled: the bytes are the values
            }

            const size_t                 is = it->second;
            const qz::gguf_tensor_info & st = in.tensors[is];
            const int64_t                ns = st.n_elements();
            const bool per_row = ns == t.nrows();
            // one value per slice along the outer dimensions: an expert
            // matrix, an output channel
            bool    per_slice = false;
            int64_t n_outer   = 1;
            for (int d = (int) t.n_dims - 1; d >= 2 && !per_slice; --d) {
                n_outer  *= t.ne[d];
                per_slice = ns == n_outer;
            }
            if (st.type != QZ_TYPE_F32 || st.storage != qz::storage_kind::native ||
                (ns != 1 && !per_row && !per_slice)) {
                LOG_ERROR("tensor '%s': its scale '%s' is %s with %lld values, for %lld rows", t.name.c_str(),
                          st.name.c_str(), qz_type_name(st.type), (long long) ns, (long long) t.nrows());
                return 1;
            }

            // the scale tensor is never a conversion target of its own
            plans[is].dst_type = st.type;

            if (plans[i].dst_type == QZ_TYPE_F8_E4M3) {
                continue; // both copied as they are
            }

            std::vector<float> sc((size_t) ns);
            FILE * f = fopen(in.data_paths[st.file_idx].c_str(), "rb");
            const bool ok = f != nullptr && qz::seek64(f, (int64_t) (in.data_offset + st.offset)) &&
                            qz::read_exact(f, sc.data(), sc.size() * sizeof(float));
            if (f != nullptr) {
                fclose(f);
            }
            if (!ok) {
                LOG_ERROR("failed to read tensor '%s' from input file", st.name.c_str());
                return 1;
            }
            if (per_slice && !per_row) {
                // every row of a slice shares its value
                const int64_t rows_per = t.nrows() / ns;
                std::vector<float> rows((size_t) t.nrows());
                for (int64_t r = 0; r < t.nrows(); ++r) {
                    rows[(size_t) r] = sc[(size_t) (r / rows_per)];
                }
                sc.swap(rows);
            }
            plans[i].src_scales = std::move(sc);
            plans[is].drop      = true;
        }
    }

    // ------------------------------------------------------------------
    // integer and f8_e4m3 targets need their row scales before the header
    // is written, so those tensors are read once here and again in the
    // streaming pass
    // ------------------------------------------------------------------
    {
        std::vector<FILE *> fins(in.data_paths.size(), nullptr);
        struct FinsCloser {
            std::vector<FILE *> & fs;
            ~FinsCloser() {
                for (FILE * f : fs) {
                    if (f) {
                        fclose(f);
                    }
                }
            }
        } fins_closer{ fins };

        std::vector<char>  src_buf;
        std::vector<float> f32_buf;
        size_t             n_scaled = 0;
        size_t             n_f8     = 0;

        for (TensorPlan & plan : plans) {
            const qz::gguf_tensor_info & t = *plan.src;
            if (plan.dst_type == t.type) {
                continue; // copied as is, its int_scale.* entry (if any) rides along
            }
            const bool to_f8 = plan.dst_type == QZ_TYPE_F8_E4M3;
            if (!qz::is_integer_type(plan.dst_type)) {
                // leaving the integer types: the scales are folded into the data
                if (!plan.src_scales.empty() && qz::is_integer_type(t.type)) {
                    qz::gguf_kv_remove(in, qz::int_scale_key(t.name));
                }
                if (!to_f8) {
                    continue;
                }
            }

            if (fins[t.file_idx] == nullptr) {
                fins[t.file_idx] = fopen(in.data_paths[t.file_idx].c_str(), "rb");
                if (fins[t.file_idx] == nullptr) {
                    LOG_ERROR("failed to open input file '%s'", in.data_paths[t.file_idx].c_str());
                    return 1;
                }
            }
            FILE *       fin         = fins[t.file_idx];
            const size_t src_size    = t.nbytes();
            const size_t stored_size = t.storage_nbytes();
            src_buf.resize(std::max(src_size, stored_size));
            if (!qz::seek64(fin, (int64_t) (in.data_offset + t.offset)) ||
                !qz::read_exact(fin, src_buf.data(), stored_size)) {
                LOG_ERROR("failed to read tensor '%s' from input file", t.name.c_str());
                return 1;
            }
            qz::convert_storage_in_place(t.storage, src_buf.data(), t.n_elements());

            const int64_t n_per_row = t.ne[0];
            const int64_t nrows     = t.nrows();
            f32_buf.resize((size_t) (nrows * n_per_row));
            if (!qz_dequantize(t.type, src_buf.data(), f32_buf.data(), nrows * n_per_row)) {
                LOG_ERROR("tensor '%s': cannot dequantize source type %s", t.name.c_str(), qz_type_name(t.type));
                return 1;
            }
            if (!plan.src_scales.empty()) {
                apply_int_row_scales(f32_buf.data(), 0, nrows, n_per_row, plan.src_scales);
            }
            if (plan.convrot > 0) {
                qz::convrot_unrotate_rows(f32_buf.data(), nrows, n_per_row, plan.convrot);
            }
            if (to_f8) {
                plan.f8_rows_per_scale = f8_rows_per_scale(t, llm_layout);
                compute_f8_row_scales(f32_buf.data(), nrows, n_per_row, plan.f8_rows_per_scale, plan.dst_scales);
                n_f8++;
                continue;
            }
            compute_int_row_scales(f32_buf.data(), nrows, n_per_row, plan.dst_type, plan.dst_scales);
            qz::gguf_kv_set_f32_array(in, qz::int_scale_key(t.name), plan.dst_scales.data(), plan.dst_scales.size());
            n_scaled++;
        }

        if (n_f8 > 0) {
            LOG_INFO("%zu tensor(s) take f8_e4m3; each is stored against a scale - %s - "
                     "kept in an f32 tensor named after it (\"<name>.scale\")", n_f8,
                     llm_layout ? "one per row of a matrix" : "one per row or output channel");
        }

        if (n_scaled > 0) {
            LOG_INFO("%zu tensor(s) take an integer type; their per-row scales are stored as int_scale.<name>",
                     n_scaled);
        }
    }

    // ------------------------------------------------------------------
    // output metadata: same KVs (plus/minus int_scale.*), tensors with target
    // types and new offsets
    // ------------------------------------------------------------------
    std::vector<qz::gguf_tensor_info> out_tensors;
    out_tensors.reserve(plans.size());

    uint64_t running_offset = 0;
    // whether this plan writes a new .scale tensor after its own data
    auto writes_f8_scale = [](const TensorPlan & plan) {
        return plan.dst_type == QZ_TYPE_F8_E4M3 && plan.src->type != QZ_TYPE_F8_E4M3 && !plan.dst_scales.empty();
    };
    // the scales as they go into the file: one per group of rows that share it
    auto f8_file_scales = [](const TensorPlan & plan) {
        std::vector<float> out;
        for (size_t r = 0; r < plan.dst_scales.size(); r += (size_t) plan.f8_rows_per_scale) {
            out.push_back(plan.dst_scales[r]);
        }
        return out;
    };

    for (const TensorPlan & plan : plans) {
        if (plan.drop) {
            continue;
        }
        qz::gguf_tensor_info info = *plan.src;
        info.type    = plan.dst_type;
        info.offset  = running_offset;
        info.storage = qz::storage_kind::native; // output data is always written as `type`
        out_tensors.push_back(info);
        running_offset += qz::align_up(out_tensors.back().nbytes(), in.alignment);

        if (writes_f8_scale(plan)) {
            qz::gguf_tensor_info sc;
            sc.name   = f8_scale_name(plan.src->name);
            sc.n_dims = 1;
            sc.ne[0]  = (int64_t) f8_file_scales(plan).size();
            sc.type    = QZ_TYPE_F32;
            sc.offset  = running_offset;
            sc.storage = qz::storage_kind::native;
            out_tensors.push_back(sc);
            running_offset += qz::align_up(out_tensors.back().nbytes(), in.alignment);
        }
    }

    FILE * fout = fopen(params->output_path, "wb");
    if (fout == nullptr) {
        LOG_ERROR("failed to create output file '%s'", params->output_path);
        return 1;
    }
    FileCloser fout_closer{ fout };

    if (!qz::gguf_write_meta(fout, in, out_tensors, error)) {
        LOG_ERROR("failed to write gguf header to '%s': %s", params->output_path, error.c_str());
        return 1;
    }

    std::vector<FILE *> fins(in.data_paths.size(), nullptr);
    struct FinsCloser {
        std::vector<FILE *> & fs;
        ~FinsCloser() {
            for (FILE * f : fs) {
                if (f) {
                    fclose(f);
                }
            }
        }
    } fins_closer{ fins };

    for (size_t i = 0; i < in.data_paths.size(); ++i) {
        if (in.data_paths[i] == params->output_path) {
            LOG_ERROR("output path '%s' is also an input part", params->output_path);
            return 1;
        }
        fins[i] = fopen(in.data_paths[i].c_str(), "rb");
        if (fins[i] == nullptr) {
            LOG_ERROR("failed to reopen input file '%s'", in.data_paths[i].c_str());
            return 1;
        }
    }

    // ------------------------------------------------------------------
    // stream the tensor data
    // ------------------------------------------------------------------
    size_t total_src_bytes = 0;
    size_t total_dst_bytes = 0;
    size_t n_converted     = 0;
    size_t n_copied        = 0;
    size_t n_accelerated   = 0;
    size_t n_processed     = 0;

    std::vector<char> src_buf;
    std::vector<char> dst_buf;

    for (const TensorPlan & plan : plans) {
        if (params->cancel_cb != nullptr && params->cancel_cb(params->cancel_user_data) != 0) {
            fclose(fout);
            fout_closer.f = nullptr;
            remove(params->output_path);
            LOG_INFO("Cancelled after %zu of %zu tensors; removed partial output '%s'", n_processed, plans.size(),
                     params->output_path);
            return 2;
        }

        if (plan.drop) {
            n_processed++;
            LOG_INFO("[%3d%%] %-50s folded into its weight", (int) (100.0 * n_processed / plans.size()),
                     plan.src->name.c_str());
            continue;
        }

        const qz::gguf_tensor_info & t           = *plan.src;
        const size_t                 src_size    = t.nbytes();          // in memory, as t.type
        const size_t                 stored_size = t.storage_nbytes();  // on disk
        const int64_t                src_offset  = (int64_t) (in.data_offset + t.offset);
        FILE *                       fin         = fins[t.file_idx];

        src_buf.resize(std::max(src_size, stored_size));
        if (!qz::seek64(fin, src_offset)) {
            LOG_ERROR("failed to seek to tensor '%s' (offset %lld) in input file", t.name.c_str(),
                      (long long) src_offset);
            return 1;
        }
        if (!qz::read_exact(fin, src_buf.data(), stored_size)) {
            LOG_ERROR("failed to read tensor '%s' from input file (expected %llu bytes at offset %lld)",
                      t.name.c_str(), (unsigned long long) stored_size, (long long) src_offset);
            return 1;
        }

        // safetensors dtypes with no tensor-type equivalent (f8/f64/i64) are
        // stored in their original encoding; widen/narrow to t.type in place
        qz::convert_storage_in_place(t.storage, src_buf.data(), t.n_elements());

        const int64_t n_per_row = t.ne[0];
        const int64_t nrows     = t.nrows();

        const size_t dst_size = qz_row_size(plan.dst_type, n_per_row) * nrows;
        dst_buf.resize(dst_size);

        bool used_device = false;
        convert_tensor_data(t.type, src_buf.data(), plan.dst_type, dst_buf.data(), nrows, n_per_row, n_threads,
                            device, used_device,
                            plan.src_scales.empty() ? nullptr : &plan.src_scales,
                            plan.dst_scales.empty() ? nullptr : &plan.dst_scales, plan.convrot);
        if (used_device) {
            n_accelerated++;
        }

        if (!qz::write_exact(fout, dst_buf.data(), dst_size)) {
            LOG_ERROR("failed to write tensor '%s' to output file", t.name.c_str());
            return 1;
        }
        if (!qz::write_zero_padding(fout, dst_size, in.alignment)) {
            LOG_ERROR("failed to write tensor padding to output file");
            return 1;
        }

        if (writes_f8_scale(plan)) {
            const std::vector<float> file_scales = f8_file_scales(plan);
            const size_t sc_size = file_scales.size() * sizeof(float);
            if (!qz::write_exact(fout, file_scales.data(), sc_size) ||
                !qz::write_zero_padding(fout, sc_size, in.alignment)) {
                LOG_ERROR("failed to write the scale of tensor '%s' to output file", t.name.c_str());
                return 1;
            }
            total_dst_bytes += sc_size;
        }

        total_src_bytes += stored_size;
        total_dst_bytes += dst_size;
        if (plan.dst_type != t.type) {
            n_converted++;
        } else {
            n_copied++;
        }

        n_processed++;
        const int progress = (int) (100.0 * n_processed / plans.size());
        // LOG_INFO("[%3d%%] %-60s %10s -> %-10s (%8.2f MB -> %8.2f MB)", progress, plan.name.c_str(),
        // LOG_INFO("[%3d%%] %-35s %5s -> %-5s (%5.2f MB -> %5.2f MB)", progress, t.name.c_str(),
        LOG_INFO("[%3d%%] %-50s %8s -> %-8s (%7.2f MB -> %7.2f MB)%s", progress, t.name.c_str(),
                 qz_type_name(t.type), qz_type_name(plan.dst_type), stored_size / 1024.0 / 1024.0,
                 dst_size / 1024.0 / 1024.0,
                 plan.dst_scales.empty()                         ? ""
                 : plan.dst_scales.size() == 1 && nrows > 1     ? " [one scale]"
                 : plan.dst_type == QZ_TYPE_F8_E4M3 && plan.f8_rows_per_scale > 1 ? " [per-channel scale]"
                                                                 : " [per-row scale]");
    }

    fflush(fout);

    LOG_INFO("Done: %lld tensors quantized, %lld copied unchanged", (long long) n_converted, (long long) n_copied);
    if (device.enabled()) {
        LOG_INFO("Accelerator: %lld tensors converted on %s; remaining conversions used CPU fallback",
                 (long long) n_accelerated, device.name().c_str());
    }
    LOG_INFO("Total size: %.2f MB -> %.2f MB", total_src_bytes / 1024.0 / 1024.0, total_dst_bytes / 1024.0 / 1024.0);

    return 0;
}
