# Project Maya DS4: Windows Cross-Vendor AMD HIP (`gfx1100`) + NVIDIA CUDA PTX (`sm_75`) + Zen 5 AVX-512 ASM + Dual-NVMe RAID-0

Fork of [mw00/project-maya](https://github.com/mw00/project-maya) (v1.2.19, MIT license; originally built by Peasant Smith, the Project Maya contributors, and Niko1221 / Strata contributors) with Windows-specific performance patches for running 748B DeepSeek-V4.1 MoE models across **heterogeneous AMD + NVIDIA GPUs**, **Zen 5 AVX-512 VNNI assembly**, and **consumer NVMe SSDs**.

## Measured Results

- **Model:** `DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-IQ2_XXS` (748B MoE, 182 GB on disk, 40 layers, 192 routed experts/layer + 384 DSpark MTP experts, 6 active + 1 shared, 65K context).
- **Hardware:** Windows 11, AMD Radeon RX 7900 XT (20 GB, HIP `gfx1100`) + NVIDIA Quadro RTX 4000 (8 GB, in-process runtime `nvcuda.dll` PTX `sm_75`), AMD Ryzen 7 9800X3D (Zen 5 AVX-512 VNNI), 32 GB DDR5, Dual-NVMe RAID-0.

| Configuration | Decode Speed | Speedup vs Baseline | Quality / Notes |
|---|---:|---:|---|
| `llama.cpp` b12992 Vulkan (`-cmoe`) | `0.58 tok/s` | `1.0x` | Baseline |
| `maya-ds4` single PCIe 3.0 NVMe, 0 GB RAM store | `3.73 tok/s` | `6.4x` | Upstream HIP baseline |
| + 15 GB LFU RAM store (single NVMe) | `4.94 tok/s` | `8.5x` | 128.9 ms/tok disk wait |
| + Dual-NVMe RAID-0 + `DS4_STORE_UNMAP=1` + Zen 5 ASM (20 GB RX 7900 XT, no drafter) | `11.63 tok/s` | `20.1x` | 100% exact, 0 drafts |
| + 2-bit DSpark (`dspark-xs2.bin`, 20 GB RX 7900 XT) | `16.50–21.39 tok/s` | `28.4–36.9x` | 100% exact CLI / SSE |
| + **28 GB Cross-Vendor AMD HIP + NVIDIA Quadro PTX `sm_75` + Zen 5 `NT=1..6` + `iq1m_code_tab` + Quadro P0 keep-warm + committed VRAM plan (100% Exact 6-expert)** | **`17.5–18.9 tok/s`** (fresh prompts)<br>**`20.5–21.0 tok/s`** (coding prompts)<br>**`37.0–38.2 tok/s`** (warm/bench prompt, up from `29–33`) | **`30.2–65.9x`** | **100% exact** full 6-expert math; 5,379-token agent prompt prefills in `10.6 s` (`506 tok/s`) |
| + Opt-in Zero-SSD-Stall (`MAYA_DS4_DISK_SKIP_W=1.0`, `MAYA_DS4_SKIP_KEEP_MIN=2`) | **`27.8–28.9 tok/s`** (fresh)<br>**`45.3–47.0 tok/s`** (bench) | **`47.9–81.1x`** | ~2–4% perplexity delta, skips cold SSD stalls |
| + Opt-in Renormalized Top-4 (`MAYA_DS4_RESIDENT_TOPK=4`, `DISK_SKIP_W=1.0`, `SKIP_KEEP_MIN=2`, `DS4_ROUTE_PRIOR=0.08`, `FLY_WINDOW=1`) | **`53.53 tok/s`** | **`92.3x`** | Compiles cleanly, natural EOS |
| Hardware Roofline Probe (Pure 28 GB VRAM only: `RAM_SKIP_W=1.0`, `SKIP_KEEP_MIN=0`) | `107.95 tok/s` | `186.1x` | Proves 28 GB dual-GPU hardware > 100 tok/s (incoherent without RAM experts; benchmark probe only) |

## What This Fork Adds Over Upstream `mw00/project-maya` v1.2.19

1. **In-Process Cross-Vendor NVIDIA CUDA PTX `sm_75` Coprocessor (`DS4_QUADRO_CUDA=1`, [`src/ds4/ds4_quadro_cuda.hpp`](src/ds4/ds4_quadro_cuda.hpp), [`src/ds4/ds4_quadro_cuda.cpp`](src/ds4/ds4_quadro_cuda.cpp), [`src/ds4/ds4_quadro_sm75_ptx.hpp`](src/ds4/ds4_quadro_sm75_ptx.hpp)):**
   - Dynamically loads `nvcuda.dll` inside the HIP `maya-ds4.exe` process with **zero CUDA Toolkit install**, JIT-compiles hand-written Turing `sm_75` PTX 7.0 kernels (`IQ1_M`, `IQ2_XXS`, `IQ2_XS`, clamped SwiGLU+Q8, FP16 weighted sum), and optionally wakes/stops a custom Windows service if `DS4_AUX_GPU_SERVICE=<ServiceName>` is set (and `DS4_QUADRO_WAKE!=0`).
   - **Windows WDDM Compute-Engine-Only Pipeline (zero H2D/D2H Copy-Engine fences):** AVX2 Q8 host quantization -> 10 us `copy_uva_to_vram` pull (~30 KB) into L2-cached VRAM -> 256-thread 8-warp `iq_gemv_uber_t1/t2/t4/t8` with 8 KiB `.shared` format LUT + 1 KiB pre-expanded parity sign-XOR LUT -> `swiglu_quant` -> coalesced 128B/warp FP16 posted PCIe writes to UVA pinned memory -> F16C host unpack (`0.135–0.310 ms/layer` end-to-end, `112–126 GB/s`, `15 us` sync overhead, `64/64` exact greedy token parity).
   - **Quadro P8 -> P0 Keep-Warm (`DS4_QUADRO_WARM=1`, `DS4_QUADRO_FLUSH=1`):** During decode, 1–2 tiny kernel launches per layer were too small to pull the NVIDIA driver out of idle P8 clocks (`300–615 MHz` core / `405 MHz` memory vs P0's `1,935 / 6,500 MHz`). While decode uses the card, a keep-warm thread queues a 2 ms one-warp global-timer spin (zero memory traffic) on its own stream and stops after `0.5 s` idle so clocks drop back down. Result: P0 through decode, cutting exact 1-row step time from **`87–97 ms` -> `75–79 ms`** (`~65 W` vs `15–20 W` active).
   - Uploads 855 hot trunk experts (`7.34 GB` of `7.48 GB` free in `2.45 s` at `2.89 GB/s` via 4-thread NVMe->VRAM staging), kept strictly disjoint from RX 7900 XT's experts and dynamic swap cache (`2,312` unique experts in 28 GB combined VRAM + `2,090` in 18 GB RAM store = `4,402 / 8,064` in memory). Overlaps asynchronously with Zen 5 CPU + RX 7900 XT.
2. **Zen 5 AVX-512 VNNI Multi-Token (`NT=1..6`) Assembly & 1-Sum LUT Kernels ([`src/ds4/ds4_iq1m_zen5_asm.S`](src/ds4/ds4_iq1m_zen5_asm.S), [`src/ds4/ds4_iq_mt_zen5_asm.S`](src/ds4/ds4_iq_mt_zen5_asm.S), [`src/kernels/cpu/iq1v_rows.cpp`](src/kernels/cpu/iq1v_rows.cpp)):**
   - Hand-written Windows x64 EVEX AVX-512 VNNI assembly for `IQ1_M` and `IQ2_XS` (`NT=1..4`): `IQ2_XS` **10.83 GB/s** (`+14%` 1-tok, `+12%` 2-tok, 133/133 bit-exact).
   - 32 KiB 1-sum `iq1m_code_tab[4096]` (`8*g +- 1`) + single-pass `iq2xs` fused Gate+Up and 2-row Down kernels (`DS4_IQ1M_TAB=1`, `NT=1..6`, `-21.1%` CPU compute per DSpark verify round).
3. **Windows Post-Calibration Unmapped Direct NVMe I/O (`DS4_STORE_UNMAP=1`, [`src/ds4/ds4_model.cu`](src/ds4/ds4_model.cu)):**
   - Unmaps expert shards covered by `ExpertStore` right after startup calibration (`late_check(true)`), avoiding Windows' slow mapped+unbuffered coherency path and safely re-mapping on demand if an expert must be read in place when RAM hits its 4 GB floor.
4. **Per-Matrix Dual-NVMe RAID-0 Pack Helper ([`tools/ds4/raid0_pack.py`](tools/ds4/raid0_pack.py)) & Slow-Mirror Guard (`DS4_PACK_MIRROR=1`):**
   - Splits each layer's 3 expert matrices (`w1`/`w3` = 65.4% of bytes on PCIe 4.0 NVMe, `w2` = 34.6% on a second NVMe) so both SSDs stream concurrently (**6.19–7.84 GB/s** combined bandwidth).
   - At load, times any twin shard (`fast/<shard>` beside `<shard>`) with five unbuffered 2 MiB reads and skips a copy that runs under half its twin's pace.
5. **Windows Desktop Committed VRAM Accounting ([`include/maya/platform/dedicated.hpp`](include/maya/platform/dedicated.hpp), `DS4_WIN_VRAM_OTHERS=1`, `MAYA_VRAM_OTHERS_COMMITTED=1`):**
   - `hipMemGetInfo` counts only this process, and even resident desktop VRAM hides `dwm` buffers paged out by a prior run (`1.83 GB` committed vs `0.4 GB` resident). When `dwm` paged back in over the engine's expert buffers, exact steps degraded from `77 ms` to `170–210 ms`. Subtracting `max(adapter_resident, other_processes_committed)` keeps step time steady at `75–76 ms`.
6. **Windows ROCm 10.2 `gfx1100` Fixes ([`build_ds4_hip_gfx1100.bat`](build_ds4_hip_gfx1100.bat), [`src/ds4/ds4_model.cu`](src/ds4/ds4_model.cu)):**
   - **1-row FP16 prompt GEMM fix (`DS4_GEMM_ONE_ROW=1`):** rocBLAS on ROCm 10.2 Windows fails 1-row FP16xFP16->FP32 GEMMs (`hipErrorInvalidKernelFile`, `cublasGemmEx: status 6`), crashing long agent prompts (e.g. 5,379 tokens, `n=4096, k=1280`). Padding with a zero row runs cleanly (`10.6 s` prefill = `506 tok/s`); 2–63 row failures retry through hipBLASLt.
   - **Lookahead skips Quadro experts**, **`DS4_QUADRO_EXTRA_MB=N`** (opt-in pool past `cuMemGetInfo`'s conservative Windows free report: `941` vs `855` experts with `700`), and extended `STAT` / `DS4_ROUTE_TRACE` telemetry.

## Build (Windows + AMD RDNA3 + Optional NVIDIA Aux GPU)

Prerequisites: Visual Studio 2022 Build Tools (C++ workload), Ninja, Python 3.12, and an AMD TheRock ROCm Windows SDK venv (no CUDA Toolkit required: `nvcuda.dll` from the NVIDIA driver is loaded at runtime).

```powershell
$env:ROCM_VENV = "C:\path\to\.rocm-win"
$env:GPU_ARCH  = "gfx1100"   # RX 7900 XT / XTX
.\build_ds4_hip_gfx1100.bat maya-ds4
```

## Run (100% Exact 28 GB Hybrid Default)

```powershell
$env:DS4_QUADRO_CUDA      = "1"
$env:DS4_QUADRO_WARM      = "1"
$env:DS4_IQ1M_ASM         = "1"
$env:DS4_IQ1M_TAB         = "1"
$env:DS4_MARKOV_Q8        = "1"
$env:DS4_HC_FUSE          = "2"
$env:DS4_HC_MSN           = "1"
$env:DS4_LANE_XQ          = "1"
$env:DS4_STORE_UNMAP      = "1"
$env:DS4_STORE_AHEAD      = "0"
$env:DS4_STREAM           = "0"
$env:MAYA_DS4_DSPARK_CUM  = "0"
$env:MAYA_DS4_DISK_SKIP_W = "0"   # Set 1.0 + MAYA_DS4_SKIP_KEEP_MIN=2 for Zero-SSD-Stall fast mode

.\build-hip-gfx1100\maya-ds4.exe --pack path\to\pack --ssd-cache 18 --ssd-policy lru `
  --reserve-mib 256 --experts 6 --cpu-threads 8 --suffix-draft 3 --max-context 65536 `
  --dspark on --dspark-conf 0.35 --ids @bench_prompt.ids --n 128
```

> **HIP `gfx1100` note:** Do **not** enable `DS4_ROUTE_FUSE=2` / `DS4_ROUTE_WARP=1` / `DS4_PUB_FOLD=1` on RDNA3 HIP builds — they cause routing corruption / repetition loops on long generations.
> **Windows 32 GB RAM note:** Keep `--ssd-cache` at least 5–6 GB below free physical RAM (`<= 18` GB on a 32 GB machine).

## License

MIT — see [`LICENSE`](LICENSE) and [`LICENSES.md`](LICENSES.md). Full credit to Peasant Smith / Project Maya (`mw00/project-maya`) and Niko1221 / Strata for the underlying `maya-ds4` architecture and engine. The Qwen4 engine (`src/qwen4moe/`) remains under the Project Maya Attribution License 1.0 (*Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*).
