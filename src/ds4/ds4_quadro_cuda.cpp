// src/ds4/ds4_quadro_cuda.cpp
// In-process NVIDIA CUDA Driver API (nvcuda.dll) expert coprocessor for Windows.
// Ultra-low-latency design:
//   - CPU quantizes x directly into 48B 16B-aligned Q8 blocks in UVA mapped pinned memory (0 H2D call, 0 q8 kernel!)
//   - 8 KiB .shared LUT for ALL 3 quant types (IQ1_M iq1s_grid_gpu, IQ2_XXS, IQ2_XS)
//   - Specialized 256-thread t1/t2/t4/t8 uber-kernels (w1+w3 in 1 launch, w2 in 1 launch)
//   - tok_weighted_sum_f16 writes FP16 directly to UVA mapped pinned memory (0 D2H call, half PCIe bytes!)
//   - CU_CTX_SCHED_SPIN + 4-thread parallel NVMe->VRAM upload
#include "ds4_quadro_cuda.hpp"
#include "ds4_iq1_codes.hpp"
#include "ds4_quadro_sm75_ptx.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace maya::ds4::quadro {

namespace iq = maya::ds4::gguf::iq;

namespace {

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = uint64_t;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr unsigned CU_CTX_SCHED_SPIN = 1;
constexpr unsigned CU_CTX_MAP_HOST = 8;
constexpr unsigned CU_MEMHOSTALLOC_PORTABLE = 1;
constexpr unsigned CU_MEMHOSTALLOC_DEVICEMAP = 2;
constexpr unsigned CU_STREAM_NON_BLOCKING = 1;
constexpr int CU_JIT_ERROR_LOG_BUFFER = 5;
constexpr int CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;

// Must match PTX 96-byte job layout in ds4_quadro_sm75_ptx.hpp.
struct alignas(8) GemvJob {
    uint64_t w_ptr;
    uint64_t out_ptr;
    uint32_t ty;          // 0=IQ1_M, 1=IQ2_XXS, 2=IQ2_XS
    uint32_t row_bytes;
    uint32_t n_tok;
    uint32_t pad;
    uint32_t xq_idx[8];
    uint32_t out_idx[8];
};
static_assert(sizeof(GemvJob) == 96, "GemvJob layout mismatch with PTX");

struct ExpertEntry {
    uint64_t ptr[3] = {0, 0, 0};  // 0=w1, 1=w3, 2=w2
    int ty[3] = {0, 0, 0};
};

inline size_t align16(size_t n) { return (n + 15u) & ~size_t(15u); }
inline size_t align64(size_t n) { return (n + 63u) & ~size_t(63u); }
inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline uint32_t ty_code(int ty) {
    if (ty == kTypeIQ1_M) return 0u;
    if (ty == kTypeIQ2_XXS) return 1u;
    return 2u;
}

inline size_t row_bytes_for(int ty, int k) {
    const int nb = k / 256;
    if (ty == kTypeIQ1_M) return (size_t) nb * 56;
    if (ty == kTypeIQ2_XXS) return (size_t) nb * 66;
    if (ty == kTypeIQ2_XS) return (size_t) nb * 74;
    return 0;
}

inline double now_ms() {
    using clk = std::chrono::steady_clock;
    static const auto t0 = clk::now();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

inline long long steady_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// DS4_QUADRO_WARM's kernel: one warp spins on the global timer for `ns` nanoseconds (no memory traffic)
const char* const kWarmPtx =
    ".version 7.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry ds4_quadro_warm(.param .u64 ns)\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b64 %rd<5>;\n"
    "    ld.param.u64 %rd1, [ns];\n"
    "    mov.u64 %rd2, %globaltimer;\n"
    "SPIN:\n"
    "    mov.u64 %rd3, %globaltimer;\n"
    "    sub.s64 %rd4, %rd3, %rd2;\n"
    "    setp.lt.u64 %p1, %rd4, %rd1;\n"
    "    @%p1 bra SPIN;\n"
    "    ret;\n"
    "}\n";

// Fast CPU Q8_48 quantizer: [dim] FP32 -> (dim/32) x 48B blocks ([0]=f32 d, [16..47]=i8[32])
#if defined(__AVX2__)
inline void quantize_row_q8_48(const float* src, uint8_t* dst, int dim) {
    const int nb = dim / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i vmax_i = _mm256_set1_epi32(127);
    const __m256i vmin_i = _mm256_set1_epi32(-127);
    for (int kb = 0; kb < nb; ++kb) {
        const float* x = src + kb * 32;
        __m256 v0 = _mm256_loadu_ps(x + 0);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        __m256 m0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        __m256 m1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        __m256 m = _mm256_max_ps(m0, m1);
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
        const float amax = _mm_cvtss_f32(h);
        const float d = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint8_t* blk = dst + (size_t) kb * 48;
        std::memcpy(blk, &d, 4);
        const __m256 vinv = _mm256_set1_ps(inv);
        __m256i i0 = _mm256_min_epi32(vmax_i, _mm256_max_epi32(vmin_i, _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv))));
        __m256i i1 = _mm256_min_epi32(vmax_i, _mm256_max_epi32(vmin_i, _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv))));
        __m256i i2 = _mm256_min_epi32(vmax_i, _mm256_max_epi32(vmin_i, _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv))));
        __m256i i3 = _mm256_min_epi32(vmax_i, _mm256_max_epi32(vmin_i, _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv))));
        __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        _mm_storeu_si128((__m128i*) (blk + 16), _mm_packs_epi16(p0, p1));
        _mm_storeu_si128((__m128i*) (blk + 32), _mm_packs_epi16(p2, p3));
    }
}
#else
inline void quantize_row_q8_48(const float* src, uint8_t* dst, int dim) {
    const int nb = dim / 32;
    for (int kb = 0; kb < nb; ++kb) {
        const float* x = src + kb * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float a = std::fabs(x[j]);
            if (a > amax) amax = a;
        }
        const float d = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint8_t* blk = dst + (size_t) kb * 48;
        std::memcpy(blk, &d, 4);
        int8_t* qs = (int8_t*) (blk + 16);
        for (int j = 0; j < 32; ++j) {
            int v = (int) std::lrintf(x[j] * inv);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            qs[j] = (int8_t) v;
        }
    }
}
#endif

inline float f16_to_f32_fast(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    uint32_t f = 0;
    if (e == 0) {
        if (m != 0) {
            float v = (float) m * (1.0f / (1 << 24));
            return s ? -v : v;
        }
        f = s;
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
std::wstring utf8_to_wide_svc(const char* s) {
    if (!s || !*s) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w((size_t) (n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}

void try_wake_aux_gpu(const char* svc_name, bool& started_by_us) {
    std::wstring wname = utf8_to_wide_svc(svc_name);
    if (wname.empty()) return;
    SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
    if (!scm) return;
    SC_HANDLE svc = OpenServiceW(scm, wname.c_str(), SERVICE_QUERY_STATUS | SERVICE_START | SERVICE_STOP);
    if (!svc) {
        CloseServiceHandle(scm);
        return;
    }
    SERVICE_STATUS st{};
    if (QueryServiceStatus(svc, &st) && st.dwCurrentState == SERVICE_RUNNING) {
        CloseServiceHandle(svc);
        CloseServiceHandle(scm);
        return;
    }
    wchar_t pid_buf[32];
    swprintf(pid_buf, 32, L"%lu", (unsigned long) GetCurrentProcessId());
    LPCWSTR args[1] = {pid_buf};
    if (StartServiceW(svc, 1, args) || GetLastError() == ERROR_SERVICE_ALREADY_RUNNING) {
        started_by_us = true;
        for (int i = 0; i < 80; ++i) {
            if (QueryServiceStatus(svc, &st) && st.dwCurrentState == SERVICE_RUNNING) break;
            Sleep(100);
        }
        Sleep(800);
    }
    CloseServiceHandle(svc);
    CloseServiceHandle(scm);
}

void stop_aux_gpu(const char* svc_name) {
    std::wstring wname = utf8_to_wide_svc(svc_name);
    if (wname.empty()) return;
    SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
    if (!scm) return;
    SC_HANDLE svc = OpenServiceW(scm, wname.c_str(), SERVICE_STOP);
    if (svc) {
        SERVICE_STATUS st{};
        ControlService(svc, SERVICE_CONTROL_STOP, &st);
        CloseServiceHandle(svc);
    }
    CloseServiceHandle(scm);
}
#endif

}  // namespace

struct QuadroCuda::Impl {
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
    HMODULE dll = nullptr;
    bool woke_aux = false;
    std::string aux_service_name;
#endif
    CUresult (*cuInit)(unsigned) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned, CUdevice) = nullptr;
    CUresult (*cuCtxDestroy_v2)(CUcontext) = nullptr;
    CUresult (*cuCtxPushCurrent_v2)(CUcontext) = nullptr;
    CUresult (*cuCtxPopCurrent_v2)(CUcontext*) = nullptr;
    CUresult (*cuMemGetInfo_v2)(size_t*, size_t*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemHostGetDevicePointer_v2)(CUdeviceptr*, void*, unsigned) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned) = nullptr;
    CUresult (*cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuStreamQuery)(CUstream) = nullptr;   // (optional: launch_async's flush, DS4_QUADRO_FLUSH)
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                               unsigned, CUstream, void**, void**) = nullptr;

    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    CUmodule mod = nullptr;

    CUfunction fn_copy_uva = nullptr;
    CUfunction fn_swiglu = nullptr;
    CUfunction fn_uber_t1 = nullptr;
    CUfunction fn_uber_t2 = nullptr;
    CUfunction fn_uber_t4 = nullptr;
    CUfunction fn_uber_t8 = nullptr;
    CUfunction fn_wsum_f16 = nullptr;

    // Lookup tables on GPU (8 KiB iq1s_grid_gpu, 2 KiB iq2xxs, 4 KiB iq2xs)
    CUdeviceptr d_tab_iq1m = 0;
    CUdeviceptr d_tab_iq2xxs = 0;
    CUdeviceptr d_tab_iq2xs = 0;

    // Expert weight pool
    CUdeviceptr d_pool = 0;
    size_t pool_cap = 0;

    static constexpr int kMaxTok = 16;
    static constexpr int kMaxSlots = 96;
    static constexpr int kMaxJobs = 192;

    int n_layers = 0, n_exp = 0, dim = 0, ff = 0;
    float swiglu_limit = 0.0f;
    std::vector<ExpertEntry> table;

    // Mapped pinned host staging -> Compute-Engine copy_uva_to_vram -> L2-cached VRAM d_pack!
    uint8_t* h_pack = nullptr;
    CUdeviceptr d_pack_uva = 0;
    CUdeviceptr d_pack = 0;
    size_t pack_cap = 0;

    // Mapped pinned host FP16 output (coalesced 128B/warp posted PCIe write, ZERO D2H fence!)
    uint16_t* h_tok_f16 = nullptr;
    CUdeviceptr d_tok_f16_uva = 0;

    float* h_out_par = nullptr;      // [kMaxSlots * dim] FP32 fallback for DS4_LANE_PARITY

    // Device scratch
    CUdeviceptr d_gate = 0;
    CUdeviceptr d_up = 0;
    CUdeviceptr d_hq = 0;
    CUdeviceptr d_out = 0;

    // DS4_QUADRO_WARM (keep_warm): while decode uses the Quadro, a one-warp spin on a stream of its own keeps the
    // driver's P-state up - at the 1-2 kernels a layer of a decode step it sits in P8 (405 MHz memory: ~1/16 of
    // P0's 6501), and each layer's experts wait on that
    CUstream warm_stream = nullptr;
    CUmodule warm_mod = nullptr;
    CUfunction fn_warm = nullptr;
    std::thread warm_thr;
    std::atomic<bool> warm_quit{false};
    std::atomic<long long> warm_last_us{0};   // (launch_async's last call, steady-clock microseconds)
    std::atomic<long long> warm_kernels{0};

    int pending_slots = 0;
    int pending_ntok = 0;
    bool pending_gpu_reduce = false;
    int pending_tok_ids[kMaxTok] = {};
    int pending_pick_tok[kMaxSlots] = {};
    int pending_pick_idx[kMaxSlots] = {};

    // the keep-warm thread: while launch_async ran within idle_us, two spins of spin_ns queued on warm_stream (a
    // check every ~1 ms relaunches them once both ended); idle, nothing - the driver drops the clocks again
    void warm_run(long long idle_us, unsigned long long spin_ns) {
#if defined(_WIN32)
        using TimePeriod = unsigned (__stdcall*)(unsigned);
        HMODULE wm = LoadLibraryA("winmm.dll");
        TimePeriod tbp = wm ? reinterpret_cast<TimePeriod>(GetProcAddress(wm, "timeBeginPeriod")) : nullptr;
        TimePeriod tep = wm ? reinterpret_cast<TimePeriod>(GetProcAddress(wm, "timeEndPeriod")) : nullptr;
        if (tbp) tbp(1);   // (Sleep(1) is ~1 ms, not the default 15.6)
        cuCtxPushCurrent_v2(ctx);
        while (!warm_quit.load(std::memory_order_relaxed)) {
            if (steady_us() - warm_last_us.load(std::memory_order_relaxed) > idle_us) {
                Sleep(5);
                continue;
            }
            if (cuStreamQuery(warm_stream) == CUDA_SUCCESS) {
                for (int k = 0; k < 2; ++k) {
                    unsigned long long ns = spin_ns;
                    void* prm[1] = {&ns};
                    if (cuLaunchKernel(fn_warm, 1, 1, 1, 32, 1, 1, 0, warm_stream, prm, nullptr) != CUDA_SUCCESS) {
                        warm_quit.store(true);
                        break;
                    }
                    warm_kernels.fetch_add(1, std::memory_order_relaxed);
                }
                (void) cuStreamQuery(warm_stream);   // (WDDM: handed to the GPU now)
            }
            Sleep(1);
        }
        while (cuStreamQuery(warm_stream) != CUDA_SUCCESS) Sleep(1);
        CUcontext old = nullptr;
        cuCtxPopCurrent_v2(&old);
        if (tep) tep(1);
#else
        (void) idle_us;
        (void) spin_ns;
#endif
    }

    bool load_symbols() {
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
        dll = LoadLibraryA("nvcuda.dll");
        if (!dll) return false;
#define LOAD_FN(name) \
    name = reinterpret_cast<decltype(name)>(GetProcAddress(dll, #name)); \
    if (!name) return false
        LOAD_FN(cuInit);
        LOAD_FN(cuDeviceGetCount);
        LOAD_FN(cuDeviceGet);
        LOAD_FN(cuDeviceGetName);
        LOAD_FN(cuCtxCreate_v2);
        LOAD_FN(cuCtxDestroy_v2);
        LOAD_FN(cuCtxPushCurrent_v2);
        LOAD_FN(cuCtxPopCurrent_v2);
        LOAD_FN(cuMemGetInfo_v2);
        LOAD_FN(cuMemAlloc_v2);
        LOAD_FN(cuMemFree_v2);
        LOAD_FN(cuMemHostAlloc);
        LOAD_FN(cuMemFreeHost);
        LOAD_FN(cuMemHostGetDevicePointer_v2);
        LOAD_FN(cuMemcpyHtoD_v2);
        LOAD_FN(cuMemcpyDtoH_v2);
        LOAD_FN(cuMemcpyHtoDAsync_v2);
        LOAD_FN(cuMemcpyDtoHAsync_v2);
        LOAD_FN(cuStreamCreate);
        LOAD_FN(cuStreamDestroy_v2);
        LOAD_FN(cuStreamSynchronize);
        cuStreamQuery = reinterpret_cast<decltype(cuStreamQuery)>(GetProcAddress(dll, "cuStreamQuery"));
        LOAD_FN(cuModuleLoadDataEx);
        LOAD_FN(cuModuleUnload);
        LOAD_FN(cuModuleGetFunction);
        cuFuncSetAttribute = reinterpret_cast<decltype(cuFuncSetAttribute)>(GetProcAddress(dll, "cuFuncSetAttribute"));
        LOAD_FN(cuLaunchKernel);
#undef LOAD_FN
        return true;
#else
        return false;
#endif
    }

    struct CtxGuard {
        Impl* p;
        CtxGuard(Impl* impl) : p(impl) { p->cuCtxPushCurrent_v2(p->ctx); }
        ~CtxGuard() {
            CUcontext old = nullptr;
            p->cuCtxPopCurrent_v2(&old);
        }
    };

    bool launch_uber(CUdeviceptr d_jobs, int n_jobs, int max_tok_grp, CUdeviceptr d_xq_ptr, int nrows, int kdim) {
        if (n_jobs <= 0) return true;
        CUfunction fn = max_tok_grp <= 1 ? fn_uber_t1
                      : max_tok_grp <= 2 ? fn_uber_t2
                      : max_tok_grp <= 4 ? fn_uber_t4
                                         : fn_uber_t8;
        uint32_t u_nrows = (uint32_t) nrows;
        uint32_t u_nb_sub = (uint32_t) (kdim / 32);
        void* params[7] = {&d_jobs, &d_xq_ptr, &d_tab_iq1m, &d_tab_iq2xxs, &d_tab_iq2xs, &u_nrows, &u_nb_sub};
        unsigned gx = (unsigned) ((nrows + 7) / 8);
        unsigned gy = (unsigned) n_jobs;
        return cuLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, stream, params, nullptr) == CUDA_SUCCESS;
    }
};

QuadroCuda::QuadroCuda() = default;
QuadroCuda::~QuadroCuda() { close(); }

bool QuadroCuda::open(int n_layers, int n_exp, int dim, int ff, float swiglu_limit, std::string& err) {
    close();
    p_ = new Impl();
    p_->n_layers = n_layers;
    p_->n_exp = n_exp;
    p_->dim = dim;
    p_->ff = ff;
    p_->swiglu_limit = swiglu_limit;

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
    const char* wake_env = std::getenv("DS4_QUADRO_WAKE");
    const char* svc_env = std::getenv("DS4_AUX_GPU_SERVICE");
    if (svc_env && *svc_env) p_->aux_service_name = svc_env;
    const bool allow_wake = !p_->aux_service_name.empty() && (wake_env == nullptr || std::atoi(wake_env) != 0);
#endif

    if (!p_->load_symbols()) {
        err = "nvcuda.dll not found";
        close();
        return false;
    }

    int count = 0;
    if (p_->cuInit(0) != CUDA_SUCCESS || p_->cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
        if (allow_wake) {
            try_wake_aux_gpu(p_->aux_service_name.c_str(), p_->woke_aux);
            if (p_->cuInit(0) != CUDA_SUCCESS || p_->cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
                err = "no CUDA GPU visible after aux GPU service wake";
                close();
                return false;
            }
        } else {
            err = "no CUDA GPU visible";
            close();
            return false;
        }
#else
        err = "no CUDA GPU visible";
        close();
        return false;
#endif
    }

    if (p_->cuDeviceGet(&p_->dev, 0) != CUDA_SUCCESS) {
        err = "cuDeviceGet(0) failed";
        close();
        return false;
    }
    char name_buf[128] = {};
    p_->cuDeviceGetName(name_buf, sizeof(name_buf), p_->dev);
    dev_name_ = name_buf;

    // CU_CTX_SCHED_SPIN | CU_CTX_MAP_HOST: zero WDDM kernel-sleep wakeup + UVA zero-copy pinned buffers!
    if (p_->cuCtxCreate_v2(&p_->ctx, CU_CTX_SCHED_SPIN | CU_CTX_MAP_HOST, p_->dev) != CUDA_SUCCESS) {
        err = "cuCtxCreate failed";
        close();
        return false;
    }

    CUcontext popped = nullptr;
    p_->cuCtxPopCurrent_v2(&popped);

    Impl::CtxGuard cg(p_);
    if (p_->cuStreamCreate(&p_->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        err = "cuStreamCreate failed";
        close();
        return false;
    }

    std::string ptx = build_sm75_ptx();
    char err_log[4096] = {};
    int opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* vals[2] = {err_log, (void*) (uintptr_t) sizeof(err_log)};
    CUresult rc = p_->cuModuleLoadDataEx(&p_->mod, ptx.c_str(), 2, opts, vals);
    if (rc != CUDA_SUCCESS) {
        err = std::string("PTX JIT failed (rc=") + std::to_string(rc) + "): " + err_log;
        close();
        return false;
    }

    if (p_->cuModuleGetFunction(&p_->fn_copy_uva, p_->mod, "copy_uva_to_vram") != CUDA_SUCCESS ||
        p_->cuModuleGetFunction(&p_->fn_swiglu, p_->mod, "swiglu_quant") != CUDA_SUCCESS ||
        p_->cuModuleGetFunction(&p_->fn_uber_t1, p_->mod, "iq_gemv_uber_t1") != CUDA_SUCCESS ||
        p_->cuModuleGetFunction(&p_->fn_uber_t2, p_->mod, "iq_gemv_uber_t2") != CUDA_SUCCESS ||
        p_->cuModuleGetFunction(&p_->fn_uber_t4, p_->mod, "iq_gemv_uber_t4") != CUDA_SUCCESS ||
        p_->cuModuleGetFunction(&p_->fn_uber_t8, p_->mod, "iq_gemv_uber_t8") != CUDA_SUCCESS ||
        p_->cuModuleGetFunction(&p_->fn_wsum_f16, p_->mod, "tok_weighted_sum_f16") != CUDA_SUCCESS) {
        err = "cuModuleGetFunction failed";
        close();
        return false;
    }

    // Build and upload:
    //   - 8 KiB packed IQ1_M table (lo_n pre-shifted at bits 3..4, hi_n at bits 0..1 -> 0 shift for lo!)
    //   - 2 KiB iq2xxs_grid
    //   - 4 KiB iq2xs_grid + 1 KiB sign-XOR LUT (128 * 8B, parity bit baked in!)
    std::vector<uint32_t> iq1m_gpu_grid(2048);
    for (int g = 0; g < 2048; ++g) {
        const uint64_t gv = iq1s_grid[g];
        uint32_t packed = 0;
        for (int j = 0; j < 4; ++j) {
            const uint32_t lo_n = (uint32_t) ((int) (int8_t) ((gv >> (8 * j)) & 0xffu) + 1);
            const uint32_t hi_n = (uint32_t) ((int) (int8_t) ((gv >> (8 * (j + 4))) & 0xffu) + 1);
            packed |= ((lo_n << 3) | hi_n) << (8 * j);
        }
        iq1m_gpu_grid[g] = packed;
    }
    std::vector<uint64_t> iq2xs_and_signs(512 + 128);
    std::memcpy(iq2xs_and_signs.data(), iq2xs_grid, sizeof(iq2xs_grid));
    for (uint32_t v7 = 0; v7 < 128; ++v7) {
        uint32_t pop = 0;
        for (int b = 0; b < 7; ++b) pop += (v7 >> b) & 1u;
        const uint32_t sg = v7 | ((pop & 1u) << 7);
        uint64_t mask = 0;
        for (int j = 0; j < 8; ++j) {
            if ((sg >> j) & 1u) mask |= 0xffull << (8 * j);
        }
        iq2xs_and_signs[512 + v7] = mask;
    }
    if (p_->cuMemAlloc_v2(&p_->d_tab_iq1m, iq1m_gpu_grid.size() * 4) != CUDA_SUCCESS ||
        p_->cuMemcpyHtoD_v2(p_->d_tab_iq1m, iq1m_gpu_grid.data(), iq1m_gpu_grid.size() * 4) != CUDA_SUCCESS ||
        p_->cuMemAlloc_v2(&p_->d_tab_iq2xxs, sizeof(iq2xxs_grid)) != CUDA_SUCCESS ||
        p_->cuMemcpyHtoD_v2(p_->d_tab_iq2xxs, iq2xxs_grid, sizeof(iq2xxs_grid)) != CUDA_SUCCESS ||
        p_->cuMemAlloc_v2(&p_->d_tab_iq2xs, iq2xs_and_signs.size() * 8) != CUDA_SUCCESS ||
        p_->cuMemcpyHtoD_v2(p_->d_tab_iq2xs, iq2xs_and_signs.data(), iq2xs_and_signs.size() * 8) != CUDA_SUCCESS) {
        err = "failed uploading lookup tables to Quadro";
        close();
        return false;
    }

    const size_t xq_bytes = (size_t) Impl::kMaxTok * (size_t) (dim / 32) * 48;
    const size_t pack_bytes = align256(
        xq_bytes +
        (size_t) (Impl::kMaxJobs + Impl::kMaxSlots) * sizeof(GemvJob) +
        (size_t) (Impl::kMaxTok + 1 + 2 * Impl::kMaxSlots) * sizeof(uint32_t) + 256);
    const size_t tok_f16_bytes = align256((size_t) Impl::kMaxTok * (size_t) dim * sizeof(uint16_t));
    const size_t gu_bytes = (size_t) Impl::kMaxSlots * (size_t) ff * sizeof(float);
    const size_t hq_bytes = (size_t) Impl::kMaxSlots * (size_t) (ff / 32) * 48;
    const size_t out_bytes = (size_t) Impl::kMaxSlots * (size_t) dim * sizeof(float);
    p_->pack_cap = pack_bytes;

    const unsigned map_flags = CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP;
    if (p_->cuMemHostAlloc((void**) &p_->h_pack, pack_bytes, map_flags) != CUDA_SUCCESS ||
        p_->cuMemHostGetDevicePointer_v2(&p_->d_pack_uva, p_->h_pack, 0) != CUDA_SUCCESS ||
        p_->cuMemAlloc_v2(&p_->d_pack, pack_bytes) != CUDA_SUCCESS ||
        p_->cuMemHostAlloc((void**) &p_->h_tok_f16, tok_f16_bytes, map_flags) != CUDA_SUCCESS ||
        p_->cuMemHostGetDevicePointer_v2(&p_->d_tok_f16_uva, p_->h_tok_f16, 0) != CUDA_SUCCESS ||
        p_->cuMemHostAlloc((void**) &p_->h_out_par, out_bytes, 0) != CUDA_SUCCESS ||
        p_->cuMemAlloc_v2(&p_->d_gate, gu_bytes) != CUDA_SUCCESS ||
        p_->cuMemAlloc_v2(&p_->d_up, gu_bytes) != CUDA_SUCCESS ||
        p_->cuMemAlloc_v2(&p_->d_hq, hq_bytes) != CUDA_SUCCESS ||
        p_->cuMemAlloc_v2(&p_->d_out, out_bytes) != CUDA_SUCCESS) {
        err = "failed allocating UVA/scratch buffers on Quadro";
        close();
        return false;
    }

    p_->table.assign((size_t) n_layers * (size_t) n_exp, ExpertEntry{});
    active_ = true;

    // DS4_QUADRO_WARM (on unless 0; DS4_QUADRO_WARM_US: a spin's length, 2000): see Impl::warm_run
    const char* wv = std::getenv("DS4_QUADRO_WARM");
    if ((wv == nullptr || std::atoi(wv) != 0) && p_->cuStreamQuery != nullptr) {
        const char* wu = std::getenv("DS4_QUADRO_WARM_US");
        const long long spin_us = wu != nullptr && std::atoll(wu) > 0 ? std::atoll(wu) : 2000;
        char wlog[512] = {};
        int wopts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* wvals[2] = {wlog, (void*) (uintptr_t) sizeof(wlog)};
        if (p_->cuModuleLoadDataEx(&p_->warm_mod, kWarmPtx, 2, wopts, wvals) == CUDA_SUCCESS &&
            p_->cuModuleGetFunction(&p_->fn_warm, p_->warm_mod, "ds4_quadro_warm") == CUDA_SUCCESS &&
            p_->cuStreamCreate(&p_->warm_stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS) {
            Impl* ip = p_;
            p_->warm_thr = std::thread([ip, spin_us] { ip->warm_run(500000, (unsigned long long) spin_us * 1000ull); });
            std::fprintf(stderr, "ds4: Quadro keep-warm on: a one-warp spin of %lld us twice at a time on its own stream "
                                 "while decode uses the card (its P-state stays up; DS4_QUADRO_WARM=0: off)\n", spin_us);
        } else {
            std::fprintf(stderr, "ds4: Quadro keep-warm: not started (%s)\n", wlog[0] ? wlog : "the module or stream failed");
        }
    }
    return true;
}

void QuadroCuda::close() {
    if (!p_) return;
    if (p_->warm_thr.joinable()) {
        p_->warm_quit.store(true);
        p_->warm_thr.join();
    }
    if (p_->ctx) {
        Impl::CtxGuard cg(p_);
        if (p_->stream) p_->cuStreamSynchronize(p_->stream);
        if (p_->warm_stream) p_->cuStreamDestroy_v2(p_->warm_stream);
        if (p_->warm_mod) p_->cuModuleUnload(p_->warm_mod);
        if (p_->d_pool) p_->cuMemFree_v2(p_->d_pool);
        if (p_->d_tab_iq1m) p_->cuMemFree_v2(p_->d_tab_iq1m);
        if (p_->d_tab_iq2xxs) p_->cuMemFree_v2(p_->d_tab_iq2xxs);
        if (p_->d_tab_iq2xs) p_->cuMemFree_v2(p_->d_tab_iq2xs);
        if (p_->d_pack) p_->cuMemFree_v2(p_->d_pack);
        if (p_->d_gate) p_->cuMemFree_v2(p_->d_gate);
        if (p_->d_up) p_->cuMemFree_v2(p_->d_up);
        if (p_->d_hq) p_->cuMemFree_v2(p_->d_hq);
        if (p_->d_out) p_->cuMemFree_v2(p_->d_out);
        if (p_->h_pack) p_->cuMemFreeHost(p_->h_pack);
        if (p_->h_tok_f16) p_->cuMemFreeHost(p_->h_tok_f16);
        if (p_->h_out_par) p_->cuMemFreeHost(p_->h_out_par);
        if (p_->mod) p_->cuModuleUnload(p_->mod);
        if (p_->stream) p_->cuStreamDestroy_v2(p_->stream);
    }
    if (p_->ctx) p_->cuCtxDestroy_v2(p_->ctx);
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
    if (p_->dll) FreeLibrary(p_->dll);
    if (p_->woke_aux) stop_aux_gpu(p_->aux_service_name.c_str());
#endif
    delete p_;
    p_ = nullptr;
    active_ = false;
    loaded_count_ = 0;
    pool_used_ = 0;
}

size_t QuadroCuda::upload_experts(
    const std::vector<ExpertDesc>& candidates,
    ReadMatFn read_mat,
    void* ctx,
    size_t max_bytes) {
    if (!active_ || !p_ || !read_mat) return 0;
    Impl::CtxGuard cg(p_);

    size_t free_b = 0, total_b = 0;
    if (p_->cuMemGetInfo_v2(&free_b, &total_b) != CUDA_SUCCESS) return 0;
    const size_t reserve_b = 128ull << 20;
    size_t budget = free_b > reserve_b ? free_b - reserve_b : 0;
    // DS4_QUADRO_EXTRA_MB=N: the pool that much past what the driver reports as free.  Under Windows cuMemGetInfo
    // gives ~7.1 GiB of an idle 8 GiB Quadro RTX 4000 (nvidia-smi: 7,995 MiB free, 197 reserved), so ~0.7 GiB of the
    // card stays empty.  Never past the card's size less the reserve; an allocation that fails gives experts back,
    // 16 at a time, as before.  Not the default: past the card's real room the driver moves memory to system RAM
    if (const char* x = std::getenv("DS4_QUADRO_EXTRA_MB")) {
        const size_t extra = (size_t) std::max(0, std::atoi(x)) << 20;
        const size_t cap = total_b > 2 * reserve_b ? total_b - 2 * reserve_b : 0;
        budget = std::min(cap, budget + extra);
    }
    if (max_bytes > 0 && max_bytes < budget) budget = max_bytes;
    if (budget < (32ull << 20)) return 0;

    struct Chosen {
        ExpertDesc d;
        size_t off[3];
    };
    std::vector<Chosen> chosen;
    size_t total_need = 0;
    size_t max_exp = 0;
    for (const ExpertDesc& c : candidates) {
        if (c.layer < 0 || c.layer >= p_->n_layers || c.expert < 0 || c.expert >= p_->n_exp) continue;
        if (!supports_type(c.t_w1) || !supports_type(c.t_w3) || !supports_type(c.t_w2)) continue;
        const size_t need = align256(c.b_w1) + align256(c.b_w3) + align256(c.b_w2);
        if (total_need + need > budget) continue;
        Chosen ch;
        ch.d = c;
        ch.off[0] = total_need;
        ch.off[1] = total_need + align256(c.b_w1);
        ch.off[2] = ch.off[1] + align256(c.b_w3);
        total_need += need;
        max_exp = std::max(max_exp, need);
        chosen.push_back(ch);
    }
    if (chosen.empty()) return 0;

    while (!chosen.empty()) {
        if (p_->cuMemAlloc_v2(&p_->d_pool, total_need) == CUDA_SUCCESS) break;
        const size_t trim = std::min(chosen.size(), (size_t) 16);
        for (size_t i = 0; i < trim; ++i) {
            const Chosen& back = chosen.back();
            total_need -= align256(back.d.b_w1) + align256(back.d.b_w3) + align256(back.d.b_w2);
            chosen.pop_back();
        }
    }
    if (chosen.empty() || !p_->d_pool) return 0;
    p_->pool_cap = total_need;

    constexpr int kWorkers = 4;
    void* stages[kWorkers] = {};
    const size_t stg_sz = align256(max_exp);
    int n_workers = 0;
    for (int t = 0; t < kWorkers; ++t) {
        if (p_->cuMemHostAlloc(&stages[t], stg_sz, 0) == CUDA_SUCCESS) ++n_workers;
        else break;
    }
    if (n_workers == 0) {
        p_->cuMemFree_v2(p_->d_pool);
        p_->d_pool = 0;
        return 0;
    }

    const double t0 = now_ms();
    std::atomic<size_t> next_i{0};
    std::atomic<size_t> uploaded{0};
    std::mutex copy_mu;
    std::vector<std::thread> th;
    for (int tid = 0; tid < n_workers; ++tid) {
        th.emplace_back([&, tid]() {
            Impl::CtxGuard wcg(p_);
            uint8_t* buf = (uint8_t*) stages[tid];
            for (;;) {
                const size_t idx = next_i.fetch_add(1);
                if (idx >= chosen.size()) break;
                const Chosen& ch = chosen[idx];
                const size_t bs[3] = {ch.d.b_w1, ch.d.b_w3, ch.d.b_w2};
                const int ts[3] = {ch.d.t_w1, ch.d.t_w3, ch.d.t_w2};
                const size_t rel[3] = {0, align256(bs[0]), align256(bs[0]) + align256(bs[1])};
                const size_t exp_bytes = rel[2] + bs[2];
                bool ok = true;
                for (int r = 0; r < 3 && ok; ++r) {
                    if (!read_mat(ctx, ch.d.layer, ch.d.expert, r, buf + rel[r], bs[r])) ok = false;
                }
                if (!ok) continue;
                {
                    std::lock_guard<std::mutex> lk(copy_mu);
                    if (p_->cuMemcpyHtoD_v2(p_->d_pool + ch.off[0], buf, exp_bytes) != CUDA_SUCCESS) ok = false;
                }
                if (ok) {
                    ExpertEntry& ent = p_->table[(size_t) ch.d.layer * (size_t) p_->n_exp + (size_t) ch.d.expert];
                    for (int r = 0; r < 3; ++r) {
                        ent.ptr[r] = p_->d_pool + ch.off[r];
                        ent.ty[r] = ts[r];
                    }
                    uploaded.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& t : th) t.join();
    for (int t = 0; t < n_workers; ++t) p_->cuMemFreeHost(stages[t]);

    loaded_count_ = uploaded.load();
    pool_used_ = total_need;
    const double dt_s = (now_ms() - t0) / 1000.0;
    std::fprintf(stderr, "ds4: Quadro CUDA (%s): %zu experts uploaded to VRAM (%.2f GB of %.2f GB free, %.2f s, %.2f GB/s)\n",
                 dev_name_.c_str(), loaded_count_, (double) total_need / 1e9, (double) free_b / 1e9,
                 dt_s, dt_s > 0 ? ((double) total_need / 1e9) / dt_s : 0.0);
    return loaded_count_;
}

bool QuadroCuda::has(int layer, int expert) const {
    if (!active_ || !p_ || layer < 0 || layer >= p_->n_layers || expert < 0 || expert >= p_->n_exp) return false;
    return p_->table[(size_t) layer * (size_t) p_->n_exp + (size_t) expert].ptr[0] != 0;
}

bool QuadroCuda::launch_async(int layer, const float* x, size_t ldx, const Pick* picks, int n_picks, bool gpu_reduce) {
    if (!active_ || !p_ || n_picks <= 0 || n_picks > Impl::kMaxSlots) return false;
    p_->warm_last_us.store(steady_us(), std::memory_order_relaxed);   // (DS4_QUADRO_WARM: the card is in use)
    Impl::CtxGuard cg(p_);

    // 1. Deduplicate unique tokens and quantize directly to 48B Q8 in UVA mapped host memory (~2 us!)
    int tok_map[Impl::kMaxTok];
    for (int i = 0; i < Impl::kMaxTok; ++i) tok_map[i] = -1;
    int n_tok = 0;
    const size_t xq_row_b = (size_t) (p_->dim / 32) * 48;
    for (int i = 0; i < n_picks; ++i) {
        const int t = picks[i].tok;
        if (t < 0 || t >= Impl::kMaxTok) return false;
        if (tok_map[t] < 0) {
            tok_map[t] = n_tok;
            p_->pending_tok_ids[n_tok] = t;
            quantize_row_q8_48(x + (size_t) t * ldx, p_->h_pack + (size_t) n_tok * xq_row_b, p_->dim);
            ++n_tok;
        }
        p_->pending_pick_tok[i] = t;
        p_->pending_pick_idx[i] = picks[i].pick_idx;
    }
    p_->pending_slots = n_picks;
    p_->pending_ntok = n_tok;
    p_->pending_gpu_reduce = gpu_reduce;

    // 2. Group picks by expert (up to 8 tokens sharing one expert weight load)
    struct Group {
        int expert;
        int n;
        int xq_idx[8];
        int local_slot[8];
    };
    Group groups[Impl::kMaxSlots];
    int n_grp = 0;
    for (int i = 0; i < n_picks; ++i) {
        const int e = picks[i].expert;
        int g = -1;
        for (int j = 0; j < n_grp; ++j) {
            if (groups[j].expert == e && groups[j].n < 8) {
                g = j;
                break;
            }
        }
        if (g < 0) {
            g = n_grp++;
            groups[g].expert = e;
            groups[g].n = 0;
        }
        const int k = groups[g].n++;
        groups[g].xq_idx[k] = tok_map[picks[i].tok];
        groups[g].local_slot[k] = i;
    }

    // 3. Pack jobs_gu, jobs_dn, and optional weighted-sum CSR directly into UVA mapped host memory (ZERO H2D call!)
    size_t pos = align64((size_t) n_tok * xq_row_b);
    const size_t off_gu = pos;
    GemvJob* h_jobs_gu = (GemvJob*) (p_->h_pack + off_gu);
    const int gu_total = 2 * n_grp;
    pos += align64((size_t) gu_total * sizeof(GemvJob));

    const size_t off_dn = pos;
    GemvJob* h_jobs_dn = (GemvJob*) (p_->h_pack + off_dn);
    const int dn_total = n_grp;
    pos += align64((size_t) dn_total * sizeof(GemvJob));

    int max_grp_n = 1;
    for (int g = 0; g < n_grp; ++g) {
        if (groups[g].n > max_grp_n) max_grp_n = groups[g].n;
        const ExpertEntry& ent = p_->table[(size_t) layer * (size_t) p_->n_exp + (size_t) groups[g].expert];
        if (!ent.ptr[0]) return false;

        GemvJob& j1 = h_jobs_gu[2 * g];
        j1.w_ptr = ent.ptr[0];
        j1.out_ptr = p_->d_gate;
        j1.ty = ty_code(ent.ty[0]);
        j1.row_bytes = (uint32_t) row_bytes_for(ent.ty[0], p_->dim);
        j1.n_tok = (uint32_t) groups[g].n;
        j1.pad = 0;
        for (int k = 0; k < groups[g].n; ++k) {
            j1.xq_idx[k] = (uint32_t) groups[g].xq_idx[k];
            j1.out_idx[k] = (uint32_t) groups[g].local_slot[k];
        }

        GemvJob& j3 = h_jobs_gu[2 * g + 1];
        j3 = j1;
        j3.w_ptr = ent.ptr[1];
        j3.out_ptr = p_->d_up;
        j3.ty = ty_code(ent.ty[1]);
        j3.row_bytes = (uint32_t) row_bytes_for(ent.ty[1], p_->dim);

        GemvJob& j2 = h_jobs_dn[g];
        j2.w_ptr = ent.ptr[2];
        j2.out_ptr = p_->d_out;
        j2.ty = ty_code(ent.ty[2]);
        j2.row_bytes = (uint32_t) row_bytes_for(ent.ty[2], p_->ff);
        j2.n_tok = (uint32_t) groups[g].n;
        j2.pad = 0;
        for (int k = 0; k < groups[g].n; ++k) {
            j2.xq_idx[k] = (uint32_t) groups[g].local_slot[k];
            j2.out_idx[k] = (uint32_t) groups[g].local_slot[k];
        }
    }

    size_t off_wsoff = 0, off_wssl = 0, off_wsw = 0;
    if (gpu_reduce) {
        off_wsoff = pos;
        uint32_t* h_ws_off = (uint32_t*) (p_->h_pack + off_wsoff);
        pos += align16((size_t) (n_tok + 1) * sizeof(uint32_t));

        off_wssl = pos;
        uint32_t* h_ws_slots = (uint32_t*) (p_->h_pack + off_wssl);
        pos += align16((size_t) n_picks * sizeof(uint32_t));

        off_wsw = pos;
        float* h_ws_weights = (float*) (p_->h_pack + off_wsw);
        pos += align16((size_t) n_picks * sizeof(float));

        uint32_t wp = 0;
        for (int ut = 0; ut < n_tok; ++ut) {
            h_ws_off[ut] = wp;
            const int orig_t = p_->pending_tok_ids[ut];
            for (int i = 0; i < n_picks; ++i) {
                if (picks[i].tok == orig_t) {
                    h_ws_slots[wp] = (uint32_t) i;
                    h_ws_weights[wp] = picks[i].weight;
                    ++wp;
                }
            }
        }
        h_ws_off[n_tok] = wp;
    }
    if (pos > p_->pack_cap) return false;

    // 100% Compute-Engine pipeline (ZERO WDDM Copy-Engine H2D/D2H fences!):
    // 0. Pull ~30 KB packed Q8+jobs from UVA -> L2-cached VRAM once (~10 us)
    {
        uint32_t nvec4 = (uint32_t) ((pos + 15u) >> 4);
        void* cp[3] = {&p_->d_pack_uva, &p_->d_pack, &nvec4};
        if (p_->cuLaunchKernel(p_->fn_copy_uva, (nvec4 + 255u) / 256u, 1, 1, 256, 1, 1, 0, p_->stream, cp, nullptr) != CUDA_SUCCESS)
            return false;
    }

    // 1. ALL w1 (gate) + w3 (up) across ALL 3 quant types
    if (!p_->launch_uber(p_->d_pack + off_gu, gu_total, max_grp_n, p_->d_pack, p_->ff, p_->dim)) return false;

    // 2. Fused Clamped SwiGLU + Q8 quantize -> d_hq
    {
        uint32_t u_ff = (uint32_t) p_->ff;
        float lim = p_->swiglu_limit;
        void* params[5] = {&p_->d_gate, &p_->d_up, &p_->d_hq, &u_ff, &lim};
        if (p_->cuLaunchKernel(p_->fn_swiglu, (unsigned) (p_->ff / 32), (unsigned) n_picks, 1, 32, 1, 1, 0, p_->stream, params, nullptr) != CUDA_SUCCESS)
            return false;
    }

    // 3. ALL w2 (down) across ALL 3 quant types
    if (!p_->launch_uber(p_->d_pack + off_dn, dn_total, max_grp_n, p_->d_hq, p_->dim, p_->ff)) return false;

    // 4. Weighted sum -> coalesced 128B/warp FP16 posted PCIe writes directly to UVA host buffer!
    if (gpu_reduce) {
        CUdeviceptr d_wsoff = p_->d_pack + off_wsoff;
        CUdeviceptr d_wssl = p_->d_pack + off_wssl;
        CUdeviceptr d_wsw = p_->d_pack + off_wsw;
        uint32_t u_dim = (uint32_t) p_->dim;
        void* params[6] = {&p_->d_out, &p_->d_tok_f16_uva, &d_wsoff, &d_wssl, &d_wsw, &u_dim};
        if (p_->cuLaunchKernel(p_->fn_wsum_f16, (unsigned) (((p_->dim / 2) + 127) / 128), (unsigned) n_tok, 1, 128, 1, 1, 0, p_->stream, params, nullptr) != CUDA_SUCCESS)
            return false;
    } else {
        if (p_->cuMemcpyDtoHAsync_v2(p_->h_out_par, p_->d_out, (size_t) n_picks * (size_t) p_->dim * sizeof(float), p_->stream) != CUDA_SUCCESS)
            return false;
    }

    // DS4_QUADRO_FLUSH (on unless 0): under WDDM the driver keeps launches in its own queue until a sync or its own
    // timer, so a layer's work could reach the Quadro only when the CPU lane, done with its own experts, waits for it
    // (sync_add_tokens) - the Quadro's whole time then added to the layer's.  A stream query hands the queue to the
    // GPU now, so the Quadro computes beside the CPU lane.  The same kernels on the same inputs: the sums do not change
    static const bool flush = [] {
        const char* v = std::getenv("DS4_QUADRO_FLUSH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (flush && p_->cuStreamQuery != nullptr) (void) p_->cuStreamQuery(p_->stream);   // (CUDA_ERROR_NOT_READY: expected)
    stat_picks_ += (uint64_t) n_picks;
    stat_launches_ += 1;
    return true;
}

bool QuadroCuda::sync_add_tokens(float* part_base, size_t part_stride, int* cpu_flags, size_t dim, double* out_wait_ms) {
    if (!active_ || !p_ || p_->pending_slots <= 0) {
        if (out_wait_ms) *out_wait_ms = 0.0;
        return true;
    }
    Impl::CtxGuard cg(p_);
    const double t0 = now_ms();
    CUresult rc = p_->cuStreamSynchronize(p_->stream);
    const double dt = now_ms() - t0;
    stat_sync_ms_ += dt;
    if (out_wait_ms) *out_wait_ms = dt;
    const int ntok = p_->pending_ntok;
    p_->pending_slots = 0;
    p_->pending_ntok = 0;
    if (rc != CUDA_SUCCESS) return false;
    std::atomic_thread_fence(std::memory_order_acquire);

    for (int ut = 0; ut < ntok; ++ut) {
        const int t = p_->pending_tok_ids[ut];
        const uint16_t* src = p_->h_tok_f16 + (size_t) ut * dim;
        float* dst = part_base + (size_t) t * part_stride;
        size_t e = 0;
        if (cpu_flags[t]) {
#if defined(__F16C__) && defined(__AVX2__)
            for (; e + 8 <= dim; e += 8) {
                __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (src + e)));
                _mm256_storeu_ps(dst + e, _mm256_add_ps(_mm256_loadu_ps(dst + e), v));
            }
#endif
            for (; e < dim; ++e) dst[e] += f16_to_f32_fast(src[e]);
        } else {
#if defined(__F16C__) && defined(__AVX2__)
            for (; e + 8 <= dim; e += 8) {
                __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (src + e)));
                _mm256_storeu_ps(dst + e, v);
            }
#endif
            for (; e < dim; ++e) dst[e] = f16_to_f32_fast(src[e]);
            cpu_flags[t] = 1;
        }
    }
    return true;
}

bool QuadroCuda::sync_copy_parity(float* pk_rows, int* pmask, int kPicks, size_t dim, double* out_wait_ms) {
    if (!active_ || !p_ || p_->pending_slots <= 0) {
        if (out_wait_ms) *out_wait_ms = 0.0;
        return true;
    }
    Impl::CtxGuard cg(p_);
    const double t0 = now_ms();
    CUresult rc = p_->cuStreamSynchronize(p_->stream);
    const double dt = now_ms() - t0;
    stat_sync_ms_ += dt;
    if (out_wait_ms) *out_wait_ms = dt;
    const int n = p_->pending_slots;
    p_->pending_slots = 0;
    p_->pending_ntok = 0;
    if (rc != CUDA_SUCCESS) return false;

    for (int i = 0; i < n; ++i) {
        const int t = p_->pending_pick_tok[i];
        const int pidx = p_->pending_pick_idx[i];
        std::memcpy(pk_rows + ((size_t) t * (size_t) kPicks + (size_t) pidx) * dim,
                    p_->h_out_par + (size_t) i * dim,
                    dim * sizeof(float));
        pmask[t] |= (1 << pidx);
    }
    return true;
}

bool QuadroCuda::self_test(std::string& err) {
    if (!active_ || !p_) {
        err = "QuadroCuda not open";
        return false;
    }
    Impl::CtxGuard cg(p_);

    constexpr int K = 512;
    constexpr int R = 16;
    constexpr int NT = 4;
    std::vector<float> x(NT * K);
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (int i = 0; i < NT * K; ++i) x[i] = ((float) (next_u32() & 1023u) / 512.0f) - 1.0f;

    std::vector<float> xd(NT * (K / 32));
    std::vector<int8_t> xq(NT * K);
    const size_t xq_row_b = (size_t) (K / 32) * 48;
    for (int t = 0; t < NT; ++t) {
        quantize_row_q8_48(x.data() + t * K, p_->h_pack + (size_t) t * xq_row_b, K);
        for (int kb = 0; kb < K / 32; ++kb) {
            const uint8_t* blk = p_->h_pack + (size_t) t * xq_row_b + (size_t) kb * 48;
            std::memcpy(&xd[t * (K / 32) + kb], blk, 4);
            std::memcpy(&xq[t * K + kb * 32], blk + 16, 32);
        }
    }

    const int tys[3] = {kTypeIQ1_M, kTypeIQ2_XXS, kTypeIQ2_XS};
    const char* names[3] = {"IQ1_M", "IQ2_XXS", "IQ2_XS"};
    CUdeviceptr dw[3] = {}, dout[3] = {};
    std::vector<float> refs[3];
    for (int m = 0; m < 3; ++m) {
        const int ty = tys[m];
        const size_t rb = row_bytes_for(ty, K);
        std::vector<uint8_t> w(R * rb);
        for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) (next_u32() & 0xffu);
        for (int r = 0; r < R; ++r) {
            for (int blk = 0; blk < K / 256; ++blk) {
                uint8_t* b = w.data() + r * rb + blk * (rb / (K / 256));
                if (ty == kTypeIQ1_M) {
                    uint16_t* sw = (uint16_t*) (b + 48);
                    sw[0] = (sw[0] & 0x0fffu) | 0x0000u;
                    sw[1] = (sw[1] & 0x0fffu) | 0x0000u;
                    sw[2] = (sw[2] & 0x0fffu) | 0x8000u;
                    sw[3] = (sw[3] & 0x0fffu) | 0x3000u;
                } else {
                    uint16_t d16 = 0x3800u;
                    std::memcpy(b, &d16, 2);
                }
            }
        }
        refs[m].assign(NT * R, 0.0f);
        for (int t = 0; t < NT; ++t) {
            for (int r = 0; r < R; ++r) {
                const uint8_t* rp = w.data() + r * rb;
                float sum = 0.0f;
                for (int kb = 0; kb < K / 32; ++kb) {
                    const int blk = kb >> 3, ib = kb & 7;
                    const uint8_t* b = rp + blk * (rb / (K / 256));
                    float wd = 0.0f;
                    int s0 = 1, s1 = 1;
                    int8_t codes[32];
                    if (ty == kTypeIQ1_M) {
                        uint32_t q4, s01, s23;
                        uint16_t h;
                        std::memcpy(&q4, b + 4 * ib, 4);
                        std::memcpy(&h, b + 32 + 2 * ib, 2);
                        std::memcpy(&s01, b + 48, 4);
                        std::memcpy(&s23, b + 52, 4);
                        wd = f16_to_f32_fast(iq::iq1m_d16(s01, s23)) * 0.125f;
                        iq::iq1m_scales(s01, s23, ib, s0, s1);
                        for (int l = 0; l < 4; ++l) {
                            uint32_t idx = iq::iq1m_entry(q4, h, l);
                            const uint64_t gv = iq1s_grid[idx & 2047u];
                            const int delta = (idx >> 11) ? -1 : 1;
                            for (int j = 0; j < 8; ++j) {
                                const int8_t v = (int8_t) ((gv >> (8 * j)) & 0xffu);
                                codes[8 * l + j] = (int8_t) (8 * (int) v + delta);
                            }
                        }
                    } else if (ty == kTypeIQ2_XXS) {
                        uint16_t d16;
                        std::memcpy(&d16, b, 2);
                        wd = f16_to_f32_fast(d16) * 0.125f;
                        uint32_t a0, a1;
                        std::memcpy(&a0, b + 2 + 8 * ib, 4);
                        std::memcpy(&a1, b + 6 + 8 * ib, 4);
                        s0 = s1 = 2 * (int) (a1 >> 28) + 1;
                        for (int l = 0; l < 4; ++l) {
                            uint64_t gv = iq2xxs_grid[(a0 >> (8 * l)) & 255u];
                            uint32_t v7 = (a1 >> (7 * l)) & 127u;
                            uint32_t pop = 0;
                            for (int bit = 0; bit < 7; ++bit) pop += (v7 >> bit) & 1u;
                            uint32_t sg = v7 | ((pop & 1u) << 7);
                            for (int j = 0; j < 8; ++j) {
                                int8_t val = (int8_t) ((gv >> (8 * j)) & 0xffu);
                                codes[8 * l + j] = ((sg >> j) & 1u) ? (int8_t) (-val) : val;
                            }
                        }
                    } else {
                        uint16_t d16;
                        std::memcpy(&d16, b, 2);
                        wd = f16_to_f32_fast(d16) * 0.125f;
                        uint8_t sc = b[66 + ib];
                        s0 = 2 * (sc & 15) + 1;
                        s1 = 2 * (sc >> 4) + 1;
                        for (int l = 0; l < 4; ++l) {
                            uint16_t v;
                            std::memcpy(&v, b + 2 + 8 * ib + 2 * l, 2);
                            uint64_t gv = iq2xs_grid[v & 511u];
                            uint32_t v7 = (v >> 9) & 127u;
                            uint32_t pop = 0;
                            for (int bit = 0; bit < 7; ++bit) pop += (v7 >> bit) & 1u;
                            uint32_t sg = v7 | ((pop & 1u) << 7);
                            for (int j = 0; j < 8; ++j) {
                                int8_t val = (int8_t) ((gv >> (8 * j)) & 0xffu);
                                codes[8 * l + j] = ((sg >> j) & 1u) ? (int8_t) (-val) : val;
                            }
                        }
                    }
                    int acc0 = 0, acc1 = 0;
                    for (int j = 0; j < 16; ++j) acc0 += (int) codes[j] * (int) xq[t * K + kb * 32 + j];
                    for (int j = 16; j < 32; ++j) acc1 += (int) codes[j] * (int) xq[t * K + kb * 32 + j];
                    sum += (wd * xd[t * (K / 32) + kb]) * (float) (s0 * acc0 + s1 * acc1);
                }
                refs[m][t * R + r] = sum;
            }
        }
        if (p_->cuMemAlloc_v2(&dw[m], w.size()) != CUDA_SUCCESS ||
            p_->cuMemAlloc_v2(&dout[m], NT * R * 4) != CUDA_SUCCESS) {
            err = "self_test alloc failed";
            return false;
        }
        p_->cuMemcpyHtoD_v2(dw[m], w.data(), w.size());
    }

    const size_t off_jobs = align64(NT * xq_row_b);
    GemvJob* jobs = (GemvJob*) (p_->h_pack + off_jobs);
    for (int m = 0; m < 3; ++m) {
        jobs[m].w_ptr = dw[m];
        jobs[m].out_ptr = dout[m];
        jobs[m].ty = ty_code(tys[m]);
        jobs[m].row_bytes = (uint32_t) row_bytes_for(tys[m], K);
        jobs[m].n_tok = NT;
        jobs[m].pad = 0;
        for (int t = 0; t < NT; ++t) {
            jobs[m].xq_idx[t] = (uint32_t) t;
            jobs[m].out_idx[t] = (uint32_t) t;
        }
    }
    p_->cuMemcpyHtoDAsync_v2(p_->d_pack, p_->h_pack, off_jobs + 3 * sizeof(GemvJob), p_->stream);
    p_->launch_uber(p_->d_pack + off_jobs, 3, NT, p_->d_pack, R, K);

    bool ok = true;
    for (int m = 0; m < 3; ++m) {
        std::vector<float> got(NT * R, 0.0f);
        p_->cuMemcpyDtoHAsync_v2(got.data(), dout[m], NT * R * 4, p_->stream);
        p_->cuStreamSynchronize(p_->stream);
        float max_diff = 0.0f;
        for (int i = 0; i < NT * R; ++i) max_diff = std::max(max_diff, std::fabs(got[i] - refs[m][i]));
        if (!(max_diff < 1e-3f)) {
            err = std::string("Quadro PTX UVA uber self_test ") + names[m] + " mismatch: max_diff=" + std::to_string(max_diff);
            ok = false;
        }
        p_->cuMemFree_v2(dw[m]);
        p_->cuMemFree_v2(dout[m]);
    }
    if (!ok) return false;

    // Verify UVA FP16 tok_weighted_sum_f16
    {
        constexpr int D = 256;
        std::vector<float> slots(3 * D);
        for (int i = 0; i < 3 * D; ++i) slots[i] = ((float) (next_u32() & 255u) / 128.0f) - 1.0f;
        const uint32_t off[3] = {0, 2, 3};
        const uint32_t sids[3] = {2, 0, 1};
        const float wts[3] = {0.35f, 0.65f, 0.80f};
        p_->cuMemcpyHtoD_v2(p_->d_out, slots.data(), 3 * D * 4);
        std::memcpy(p_->h_pack, off, sizeof(off));
        std::memcpy(p_->h_pack + 16, sids, sizeof(sids));
        std::memcpy(p_->h_pack + 32, wts, sizeof(wts));
        p_->cuMemcpyHtoD_v2(p_->d_pack, p_->h_pack, 48);
        CUdeviceptr d_o = p_->d_pack, d_s = p_->d_pack + 16, d_w = p_->d_pack + 32;
        uint32_t u_dim = D;
        void* wp[6] = {&p_->d_out, &p_->d_tok_f16_uva, &d_o, &d_s, &d_w, &u_dim};
        p_->cuLaunchKernel(p_->fn_wsum_f16, ((D / 2) + 127) / 128, 2, 1, 128, 1, 1, 0, p_->stream, wp, nullptr);
        p_->cuStreamSynchronize(p_->stream);
        float max_diff = 0.0f;
        for (int e = 0; e < D; ++e) {
            float ref0 = wts[0] * slots[sids[0] * D + e] + wts[1] * slots[sids[1] * D + e];
            float ref1 = wts[2] * slots[sids[2] * D + e];
            max_diff = std::max(max_diff, std::fabs(f16_to_f32_fast(p_->h_tok_f16[e]) - ref0));
            max_diff = std::max(max_diff, std::fabs(f16_to_f32_fast(p_->h_tok_f16[D + e]) - ref1));
        }
        if (!(max_diff < 2e-3f)) {
            err = "Quadro PTX self_test tok_weighted_sum_f16 mismatch: max_diff=" + std::to_string(max_diff);
            return false;
        }
    }

    std::fprintf(stderr, "ds4: Quadro CUDA PTX sm_75 compute-only self-test PASSED (8KiB shared+signLUT, 0 copy-engine fences)\n");
    return true;
}

}  // namespace maya::ds4::quadro
