// src/ds4/ds4_quadro_cuda.hpp
// In-process cross-vendor NVIDIA CUDA Driver API (nvcuda.dll) expert coprocessor
// for pairing an AMD HIP lead GPU (RX 7900 XT 20 GB) with a secondary NVIDIA GPU
// (Quadro RTX 4000 8 GB) to use all 28 GB of VRAM in a single process with zero IPC.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::ds4::quadro {

// Quant types supported by our sm_75 PTX dp4a kernels (matching ggml_type IDs).
constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_XS  = 17;
constexpr int kTypeIQ1_M   = 29;

inline bool supports_type(int ty) {
    return ty == kTypeIQ1_M || ty == kTypeIQ2_XXS || ty == kTypeIQ2_XS;
}

struct ExpertDesc {
    int layer;
    int expert;
    int t_w1;      // ggml_type for w1 (gate)
    int t_w3;      // ggml_type for w3 (up)
    int t_w2;      // ggml_type for w2 (down)
    size_t b_w1;
    size_t b_w3;
    size_t b_w2;
};

struct Pick {
    int expert;
    int tok;       // token index in x (0..kWin-1)
    int pick_idx;  // pick index (0..kPicks-1)
    float weight;  // routing weight
};

// Plain C callback (no std::function / lambda needed in hipcc-compiled .cu files).
using ReadMatFn = bool (*)(void* ctx, int layer, int expert, int role, void* dst, size_t bytes);

class QuadroCuda {
public:
    QuadroCuda();
    ~QuadroCuda();

    QuadroCuda(const QuadroCuda&) = delete;
    QuadroCuda& operator=(const QuadroCuda&) = delete;

    // Initializes nvcuda.dll, optionally wakes DS4_AUX_GPU_SERVICE if set (and DS4_QUADRO_WAKE!=0),
    // compiles sm_75 PTX kernels, and allocates scratch buffers.
    bool open(int n_layers, int n_exp, int dim, int ff, float swiglu_limit, std::string& err);
    void close();

    bool active() const { return active_; }
    size_t experts_loaded() const { return loaded_count_; }
    size_t pool_bytes() const { return pool_used_; }
    const std::string& device_name() const { return dev_name_; }

    // Selects and uploads the hottest candidates that fit in Quadro free VRAM (minus reserve).
    size_t upload_experts(
        const std::vector<ExpertDesc>& candidates,
        ReadMatFn read_mat,
        void* ctx,
        size_t max_bytes);

    bool has(int layer, int expert) const;

    // Async dispatch for all Quadro-owned picks of `layer` in one batch.
    // When `gpu_reduce == true` (standard decode), Quadro computes weighted per-token sums on GPU
    // and only transfers `n_unique_tokens * dim * 4` bytes over PCIe D2H.
    // When `gpu_reduce == false` (DS4_LANE_PARITY), Quadro transfers individual slot rows.
    bool launch_async(int layer, const float* x, size_t ldx, const Pick* picks, int n_picks, bool gpu_reduce);

    // Collects GPU-reduced per-token sums into `part_base + t * part_stride` and sets `cpu_flags[t] = 1`.
    // Returns sync wait time in ms via `out_wait_ms` (optional).
    bool sync_add_tokens(float* part_base, size_t part_stride, int* cpu_flags, size_t dim, double* out_wait_ms = nullptr);

    // Collects per-pick unweighted rows (when gpu_reduce == false) into `pk_rows + (t * kPicks + i) * dim`
    // and sets `pmask[t] |= (1 << i)`.
    bool sync_copy_parity(float* pk_rows, int* pmask, int kPicks, size_t dim, double* out_wait_ms = nullptr);

    // Self-test comparing sm_75 PTX IQ1_M, IQ2_XXS, IQ2_XS, multi-token, swiglu, and weighted-sum kernels
    // against exact host scalar references.
    bool self_test(std::string& err);

    uint64_t stat_picks() const { return stat_picks_; }
    uint64_t stat_launches() const { return stat_launches_; }
    double stat_sync_ms() const { return stat_sync_ms_; }

private:
    struct Impl;
    Impl* p_ = nullptr;
    bool active_ = false;
    size_t loaded_count_ = 0;
    size_t pool_used_ = 0;
    std::string dev_name_;
    uint64_t stat_picks_ = 0;
    uint64_t stat_launches_ = 0;
    double stat_sync_ms_ = 0.0;
};

}  // namespace maya::ds4::quadro
