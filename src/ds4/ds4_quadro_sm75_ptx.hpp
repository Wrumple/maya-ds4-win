// src/ds4/ds4_quadro_sm75_ptx.hpp
// Hand-crafted NVIDIA Turing (sm_75, Quadro RTX 4000) PTX 7.0 assembly kernels
// loaded directly via nvcuda.dll (cuModuleLoadDataEx) with zero CUDA Toolkit dependency.
//
// Ultra-low-latency Windows WDDM Compute-Engine-only architecture (ZERO H2D/D2H copy-engine fences!):
//   - CPU AVX2 quantizes x to 48B Q8 blocks in UVA mapped pinned memory (~30 KB total with jobs)
//   - copy_uva_to_vram (10 us Compute Engine) pulls ~30 KB once over PCIe into L2-cached VRAM d_pack
//   - 8 KiB .shared LUT for ALL 3 formats: IQ1_M (iq1s_grid_gpu, 8 KiB), IQ2_XS (4 KiB), IQ2_XXS (2 KiB)
//   - 256 threads/CTA (8 warps = 8 rows/CTA) + specialized t1/t2/t4/t8 entry points for 100% SM occupancy
//   - tok_weighted_sum_f16 writes coalesced u32 (2x FP16 = 128B/warp) directly to UVA mapped host buffer!
#pragma once

#include <string>

namespace maya::ds4::quadro {

// 96-byte 8B-aligned GemvJob layout:
//   [0]      u64 w_ptr
//   [8]      u64 out_ptr
//   [16]     u32 ty          (0 = IQ1_M, 1 = IQ2_XXS, 2 = IQ2_XS)
//   [20]     u32 row_bytes
//   [24]     u32 n_tok       (1..8)
//   [28]     u32 pad
//   [32..63] u32 xq_idx[8]
//   [64..95] u32 out_idx[8]
inline std::string build_sm75_ptx() {
    std::string p;
    p.reserve(65536);

    p += R"PTX(
.version 7.0
.target sm_75
.address_size 64

// =========================================================================
// 0. copy_uva_to_vram: grid=((n_vec4 + 255)/256, 1, 1), block=(256, 1, 1)
//    Pulls ~30 KB packed Q8+jobs from UVA host memory to VRAM on the Compute
//    Engine, avoiding WDDM Copy-Engine <-> Compute-Engine fence overhead.
// =========================================================================
.visible .entry copy_uva_to_vram(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_nvec4
) {
    .reg .pred %p0;
    .reg .u32 %r<7>;
    .reg .u64 %rd<5>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.param.u32 %r0, [p_nvec4];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r1, %r1, 256, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 ret;

    mul.wide.u32 %rd2, %r1, 16;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.nc.v4.u32 {%r3, %r4, %r5, %r6}, [%rd3];
    st.global.v4.u32 [%rd4], {%r3, %r4, %r5, %r6};
    ret;
}

// =========================================================================
// 1. swiglu_quant: grid=(ff_blocks, n_slots), block=(32, 1, 1)
//    Clamped SwiGLU(gate, up, limit) -> 48-byte 16B-aligned Q8 blocks.
// =========================================================================
.visible .entry swiglu_quant(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_hq,
    .param .u32 p_ff,
    .param .f32 p_limit
) {
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .s32 %s<2>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_hq];
    ld.param.u32 %r0, [p_ff];
    ld.param.f32 %f10, [p_limit];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %tid.x;

    shl.b32 %r4, %r1, 5;
    add.u32 %r4, %r4, %r3;
    mad.lo.u32 %r5, %r2, %r0, %r4;
    mul.wide.u32 %rd3, %r5, 4;

    add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.f32 %f0, [%rd4];
    add.u64 %rd4, %rd1, %rd3;
    ld.global.nc.f32 %f1, [%rd4];

    setp.gt.f32 %p0, %f10, 0f00000000;
    @%p0 min.f32 %f0, %f0, %f10;
    neg.f32 %f11, %f10;
    @%p0 max.f32 %f1, %f1, %f11;
    @%p0 min.f32 %f1, %f1, %f10;

    neg.f32 %f2, %f0;
    mul.rn.f32 %f2, %f2, 0f3fb8aa3b;
    ex2.approx.f32 %f3, %f2;
    add.rn.f32 %f3, %f3, 0f3f800000;
    div.rn.f32 %f4, %f0, %f3;
    mul.rn.f32 %f0, %f4, %f1;

    abs.f32 %f5, %f0;
    mov.b32 %r8, %f5; shfl.sync.bfly.b32 %r9, %r8, 16, 0x1f, 0xffffffff; mov.b32 %f6, %r9; max.f32 %f5, %f5, %f6;
    mov.b32 %r8, %f5; shfl.sync.bfly.b32 %r9, %r8, 8,  0x1f, 0xffffffff; mov.b32 %f6, %r9; max.f32 %f5, %f5, %f6;
    mov.b32 %r8, %f5; shfl.sync.bfly.b32 %r9, %r8, 4,  0x1f, 0xffffffff; mov.b32 %f6, %r9; max.f32 %f5, %f5, %f6;
    mov.b32 %r8, %f5; shfl.sync.bfly.b32 %r9, %r8, 2,  0x1f, 0xffffffff; mov.b32 %f6, %r9; max.f32 %f5, %f5, %f6;
    mov.b32 %r8, %f5; shfl.sync.bfly.b32 %r9, %r8, 1,  0x1f, 0xffffffff; mov.b32 %f6, %r9; max.f32 %f5, %f5, %f6;

    mov.f32 %f7, 0f42fe0000;
    mov.f32 %f8, 0f3c010204;
    mul.rn.f32 %f9, %f5, %f8;
    setp.gt.f32 %p1, %f5, 0f00000000;
    mov.f32 %f12, 0f00000000;
    @%p1 div.rn.f32 %f12, %f7, %f5;

    mul.rn.f32 %f13, %f0, %f12;
    cvt.rni.s32.f32 %s0, %f13;
    max.s32 %s0, %s0, -127;
    min.s32 %s0, %s0, 127;

    shr.b32 %r6, %r0, 5;
    mad.lo.u32 %r6, %r2, %r6, %r1;
    mul.wide.u32 %rd3, %r6, 48;
    add.u64 %rd3, %rd2, %rd3;

    setp.eq.u32 %p2, %r3, 0;
    @%p2 st.global.f32 [%rd3], %f9;

    add.u32 %r7, %r3, 16;
    cvt.u64.u32 %rd4, %r7;
    add.u64 %rd4, %rd3, %rd4;
    st.global.s8 [%rd4], %s0;
    ret;
}

// =========================================================================
// 2. tok_weighted_sum_f16: grid=((dim/2 + 127)/128, n_tok_out), block=(128, 1, 1)
//    Sums w[k]*slot_out[slot[k], 2*i..2*i+1] and writes coalesced u32 (2x FP16,
//    128B/warp posted PCIe burst) directly to UVA mapped host buffer!
// =========================================================================
.visible .entry tok_weighted_sum_f16(
    .param .u64 p_slot_out,
    .param .u64 p_tok_out_f16,
    .param .u64 p_tok_off,
    .param .u64 p_slot_ids,
    .param .u64 p_weights,
    .param .u32 p_dim
) {
    .reg .pred %p<3>;
    .reg .b16 %hb<2>;
    .reg .u32 %r<9>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_slot_out];
    ld.param.u64 %rd1, [p_tok_out_f16];
    ld.param.u64 %rd2, [p_tok_off];
    ld.param.u64 %rd3, [p_slot_ids];
    ld.param.u64 %rd4, [p_weights];
    ld.param.u32 %r0, [p_dim];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 128, %r2;
    shl.b32 %r3, %r3, 1;           // elem0 = 2 * idx
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 ret;

    mov.u32 %r4, %ctaid.y;
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.u32 %r5, [%rd5];
    ld.global.nc.u32 %r6, [%rd5 + 4];

    mov.f32 %f0, 0f00000000;
    mov.f32 %f3, 0f00000000;
L_ws_loop:
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra L_ws_done;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd3, %rd6;
    ld.global.nc.u32 %r7, [%rd7];
    add.u64 %rd7, %rd4, %rd6;
    ld.global.nc.f32 %f1, [%rd7];
    mad.lo.u32 %r7, %r7, %r0, %r3;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd8, %rd0, %rd8;
    ld.global.nc.v2.f32 {%f2, %f4}, [%rd8];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    fma.rn.f32 %f3, %f1, %f4, %f3;
    add.u32 %r5, %r5, 1;
    bra L_ws_loop;
L_ws_done:
    mad.lo.u32 %r7, %r4, %r0, %r3;
    mul.wide.u32 %rd8, %r7, 2;
    add.u64 %rd8, %rd1, %rd8;
    cvt.rn.f16.f32 %hb0, %f0;
    cvt.rn.f16.f32 %hb1, %f3;
    mov.b32 %r8, {%hb0, %hb1};
    st.global.u32 [%rd8], %r8;
    ret;
}
)PTX";

    // Emit specialized 256-thread (8 warps = 8 rows/CTA) uber-kernels for max_t = 1, 2, 4, 8
    // ALL 3 quant formats use 8 KiB .shared s_tab (zero L1D thrashing!)
    auto emit_uber = [&](const char* name, int max_t) {
        p += "\n.visible .entry ";
        p += name;
        p += R"PTX((
    .param .u64 p_jobs,
    .param .u64 p_xq,
    .param .u64 p_tab_iq1m,
    .param .u64 p_tab_iq2xxs,
    .param .u64 p_tab_iq2xs,
    .param .u32 p_nrows,
    .param .u32 p_nb_sub
) {
    .shared .align 16 .b8 s_tab[8192];
    .reg .pred %p<10>;
    .reg .b16 %hb<2>;
    .reg .u16 %h<2>;
    .reg .u32 %r<44>;
    .reg .s32 %q<16>, %a<4>;
    .reg .u64 %rd<19>;
    .reg .f32 %f<6>, %acc<)PTX";
        p += std::to_string(max_t);
        p += R"PTX(>;

    ld.param.u64 %rd0, [p_jobs];
    ld.param.u64 %rd1, [p_xq];
    ld.param.u64 %rd2, [p_tab_iq1m];
    ld.param.u64 %rd12, [p_tab_iq2xxs];
    ld.param.u64 %rd13, [p_tab_iq2xs];
    ld.param.u32 %r0, [p_nrows];
    ld.param.u32 %r1, [p_nb_sub];

    mov.u32 %r3, %tid.x;
    mov.u32 %r8, %ctaid.y;
    mul.wide.u32 %rd4, %r8, 96;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.nc.u32 %r36, [%rd4 + 16];  // ty (0=IQ1_M, 1=IQ2_XXS, 2=IQ2_XS)

    // Cooperative 256-thread load of format LUT (+ 1 KiB sign LUT at s_tab+4096 for IQ2_*)
    mov.u64 %rd16, s_tab;
    add.u64 %rd18, %rd16, 4096;          // s_sign base (128 * 8B = 1 KiB) for IQ2_XXS/IQ2_XS
    setp.eq.u32 %p6, %r36, 0;
    @%p6 bra L_load_iq1m;
    setp.eq.u32 %p7, %r36, 1;
    @%p7 bra L_load_iq2xxs;

    // ty==2: IQ2_XS (4 KiB grid at +0, 1 KiB sign table at d_tab_iq2xs+4096 -> s_tab+4096)
    shl.b32 %r37, %r3, 4;
    cvt.u64.u32 %rd14, %r37;
    add.u64 %rd15, %rd13, %rd14;
    add.u64 %rd17, %rd16, %rd14;
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd15];
    st.shared.v4.u32 [%rd17], {%r38, %r39, %r40, %r41};
    setp.lt.u32 %p8, %r3, 128;
    @!%p8 bra L_load_done;
    shl.b32 %r37, %r3, 3;
    cvt.u64.u32 %rd14, %r37;
    add.u64 %rd15, %rd13, 4096;
    add.u64 %rd15, %rd15, %rd14;
    add.u64 %rd17, %rd18, %rd14;
    ld.global.nc.v2.u32 {%r38, %r39}, [%rd15];
    st.shared.v2.u32 [%rd17], {%r38, %r39};
    bra L_load_done;

L_load_iq2xxs:
    // ty==1: IQ2_XXS (2 KiB grid at +0, 1 KiB sign table at d_tab_iq2xs+4096 -> s_tab+4096)
    shl.b32 %r37, %r3, 3;
    cvt.u64.u32 %rd14, %r37;
    add.u64 %rd15, %rd12, %rd14;
    add.u64 %rd17, %rd16, %rd14;
    ld.global.nc.v2.u32 {%r38, %r39}, [%rd15];
    st.shared.v2.u32 [%rd17], {%r38, %r39};
    setp.lt.u32 %p8, %r3, 128;
    @!%p8 bra L_load_done;
    add.u64 %rd15, %rd13, 4096;
    add.u64 %rd15, %rd15, %rd14;
    add.u64 %rd17, %rd18, %rd14;
    ld.global.nc.v2.u32 {%r38, %r39}, [%rd15];
    st.shared.v2.u32 [%rd17], {%r38, %r39};
    bra L_load_done;

L_load_iq1m:
    // ty==0: IQ1_M (8 KiB packed u32 = 256 * 32B -> keeps full L1D cache & 100% occupancy!)
    shl.b32 %r37, %r3, 5;
    cvt.u64.u32 %rd14, %r37;
    add.u64 %rd15, %rd2, %rd14;
    add.u64 %rd17, %rd16, %rd14;
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd15];
    st.shared.v4.u32 [%rd17], {%r38, %r39, %r40, %r41};
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd15 + 16];
    st.shared.v4.u32 [%rd17 + 16], {%r38, %r39, %r40, %r41};

L_load_done:
    bar.sync 0;

    shr.b32 %r4, %r3, 5;            // warp 0..7
    and.b32 %r5, %r3, 31;           // lane 0..31
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;    // row
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 ret;

    ld.global.nc.u64 %rd5, [%rd4];       // w_base
    ld.global.nc.u64 %rd3, [%rd4 + 8];   // out_base
    ld.global.nc.u32 %r2,  [%rd4 + 20];  // row_bytes
    ld.global.nc.u32 %r9,  [%rd4 + 24];  // n_tok

    mul.wide.u32 %rd6, %r7, %r2;
    add.u64 %rd5, %rd5, %rd6;       // row_ptr
    mul.lo.u32 %r10, %r1, 48;       // xq_stride_bytes
)PTX";
        for (int t = 0; t < max_t; ++t) {
            p += "    mov.f32 %acc" + std::to_string(t) + ", 0f00000000;\n";
        }
        p += R"PTX(
    mov.u32 %r11, %r5;              // kb = lane
L_kb_loop:
    setp.ge.u32 %p1, %r11, %r1;
    @%p1 bra L_kb_done;

    shr.b32 %r12, %r11, 3;
    and.b32 %r13, %r11, 7;

    setp.eq.u32 %p6, %r36, 0;
    @%p6 bra L_dec_iq1m;
    setp.eq.u32 %p7, %r36, 1;
    @%p7 bra L_dec_iq2xxs;

    // ---- IQ2_XS (74 B/256, shared 4 KiB grid) ----
    mul.wide.u32 %rd7, %r12, 74;
    add.u64 %rd7, %rd5, %rd7;
    ld.global.nc.b16 %hb0, [%rd7];
    cvt.f32.f16 %f0, %hb0;
    mul.rn.f32 %f0, %f0, 0f3e000000;

    add.u32 %r14, %r13, 66;
    cvt.u64.u32 %rd8, %r14;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.nc.u8 %r19, [%rd8];
    and.b32 %r20, %r19, 15; shl.b32 %r20, %r20, 1; add.u32 %r20, %r20, 1; mov.b32 %a0, %r20;
    shr.b32 %r20, %r19, 4;  shl.b32 %r20, %r20, 1; add.u32 %r20, %r20, 1; mov.b32 %a1, %r20;

    shl.b32 %r14, %r13, 3;
    add.u32 %r14, %r14, 2;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd7, %rd9;
)PTX";
        for (int l = 0; l < 4; ++l) {
            const int qlo = 2 * l, qhi = 2 * l + 1;
            p += "    ld.global.nc.u16 %r15, [%rd9 + " + std::to_string(2 * l) + "];\n";
            p += "    and.b32 %r20, %r15, 511; shl.b32 %r20, %r20, 3; cvt.u64.u32 %rd17, %r20; add.u64 %rd17, %rd16, %rd17;\n";
            p += "    ld.shared.v2.u32 {%r21, %r22}, [%rd17];\n";
            p += "    shr.b32 %r23, %r15, 9; and.b32 %r23, %r23, 127; shl.b32 %r23, %r23, 3; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd18, %rd17;\n";
            p += "    ld.shared.v2.u32 {%r25, %r26}, [%rd17];\n";
            p += "    xor.b32 %r21, %r21, %r25; and.b32 %r24, %r25, 0x01010101; add.u32 %r21, %r21, %r24; mov.b32 %q" + std::to_string(qlo) + ", %r21;\n";
            p += "    xor.b32 %r22, %r22, %r26; and.b32 %r24, %r26, 0x01010101; add.u32 %r22, %r22, %r24; mov.b32 %q" + std::to_string(qhi) + ", %r22;\n";
        }
        p += R"PTX(
    bra L_do_dots;

L_dec_iq2xxs:
    // ---- IQ2_XXS (66 B/256, shared 2 KiB grid) ----
    mul.wide.u32 %rd7, %r12, 66;
    add.u64 %rd7, %rd5, %rd7;
    ld.global.nc.b16 %hb0, [%rd7];
    cvt.f32.f16 %f0, %hb0;
    mul.rn.f32 %f0, %f0, 0f3e000000;

    shl.b32 %r14, %r13, 3;
    add.u32 %r14, %r14, 2;
    cvt.u64.u32 %rd8, %r14;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.nc.u16 %r15, [%rd8];
    ld.global.nc.u16 %r16, [%rd8 + 2];
    shl.b32 %r16, %r16, 16; or.b32 %r15, %r15, %r16;
    ld.global.nc.u16 %r17, [%rd8 + 4];
    ld.global.nc.u16 %r18, [%rd8 + 6];
    shl.b32 %r18, %r18, 16; or.b32 %r17, %r17, %r18;

    shr.b32 %r19, %r17, 28;
    shl.b32 %r19, %r19, 1;
    add.u32 %r19, %r19, 1;
    mov.b32 %a0, %r19;
    mov.b32 %a1, %r19;
)PTX";
        for (int l = 0; l < 4; ++l) {
            const int qlo = 2 * l, qhi = 2 * l + 1;
            p += "    shr.b32 %r20, %r15, " + std::to_string(8 * l) + "; and.b32 %r20, %r20, 255; shl.b32 %r20, %r20, 3; cvt.u64.u32 %rd17, %r20; add.u64 %rd17, %rd16, %rd17;\n";
            p += "    ld.shared.v2.u32 {%r21, %r22}, [%rd17];\n";
            p += "    shr.b32 %r23, %r17, " + std::to_string(7 * l) + "; and.b32 %r23, %r23, 127; shl.b32 %r23, %r23, 3; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd18, %rd17;\n";
            p += "    ld.shared.v2.u32 {%r25, %r26}, [%rd17];\n";
            p += "    xor.b32 %r21, %r21, %r25; and.b32 %r24, %r25, 0x01010101; add.u32 %r21, %r21, %r24; mov.b32 %q" + std::to_string(qlo) + ", %r21;\n";
            p += "    xor.b32 %r22, %r22, %r26; and.b32 %r24, %r26, 0x01010101; add.u32 %r22, %r22, %r24; mov.b32 %q" + std::to_string(qhi) + ", %r22;\n";
        }
        p += R"PTX(
    bra L_do_dots;

L_dec_iq1m:
    // ---- IQ1_M (56 B/256, 8 KiB .shared iq1s_grid_gpu -> ZERO L1D thrash!) ----
    mul.wide.u32 %rd7, %r12, 56;
    add.u64 %rd7, %rd5, %rd7;

    shl.b32 %r14, %r13, 2;
    cvt.u64.u32 %rd8, %r14;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.nc.u32 %r15, [%rd8];

    shl.b32 %r14, %r13, 1;
    add.u32 %r14, %r14, 32;
    cvt.u64.u32 %rd8, %r14;
    add.u64 %rd8, %rd7, %rd8;
    ld.global.nc.u16 %r16, [%rd8];

    ld.global.nc.u32 %r17, [%rd7 + 48];
    ld.global.nc.u32 %r18, [%rd7 + 52];

    shr.b32 %r19, %r17, 12; and.b32 %r19, %r19, 0x000f;
    shr.b32 %r20, %r17, 24; and.b32 %r20, %r20, 0x00f0; or.b32 %r19, %r19, %r20;
    shr.b32 %r20, %r18, 4;  and.b32 %r20, %r20, 0x0f00; or.b32 %r19, %r19, %r20;
    shr.b32 %r20, %r18, 16; and.b32 %r20, %r20, 0xf000; or.b32 %r19, %r19, %r20;
    cvt.u16.u32 %h0, %r19;
    mov.b16 %hb0, %h0;
    cvt.f32.f16 %f0, %hb0;
    mul.rn.f32 %f0, %f0, 0f3e000000;

    setp.lt.u32 %p2, %r13, 4;
    selp.b32 %r21, %r17, %r18, %p2;
    shr.b32 %r22, %r13, 1; and.b32 %r22, %r22, 1; shl.b32 %r22, %r22, 4;
    and.b32 %r23, %r13, 1; mul.lo.u32 %r23, %r23, 6;
    add.u32 %r22, %r22, %r23;
    shr.b32 %r21, %r21, %r22;
    and.b32 %r24, %r21, 7; shl.b32 %r24, %r24, 1; add.u32 %r24, %r24, 1; mov.b32 %a0, %r24;
    shr.b32 %r25, %r21, 3; and.b32 %r25, %r25, 7; shl.b32 %r25, %r25, 1; add.u32 %r25, %r25, 1; mov.b32 %a1, %r25;
)PTX";
        // 4 unrolled groups from 8 KiB .shared s_tab (u32 packed: lo_n pre-shifted at bits 3..4, hi_n at bits 0..1)
        for (int l = 0; l < 4; ++l) {
            const int qlo = 2 * l, qhi = 2 * l + 1;
            p += "    shr.b32 %r26, %r15, " + std::to_string(8 * l) + "; and.b32 %r26, %r26, 255;\n";
            p += "    shr.b32 %r27, %r16, " + std::to_string(4 * l) + "; and.b32 %r28, %r27, 7; shl.b32 %r28, %r28, 8; or.b32 %r26, %r26, %r28;\n";
            p += "    shl.b32 %r26, %r26, 2; cvt.u64.u32 %rd17, %r26; add.u64 %rd17, %rd16, %rd17;\n";
            p += "    ld.shared.u32 %r29, [%rd17];\n";
            p += "    and.b32 %r27, %r27, 8; setp.ne.u32 %p9, %r27, 0; selp.b32 %r28, 0x77777777, 0x79797979, %p9;\n";
            p += "    and.b32 %r26, %r29, 0x18181818; add.u32 %r26, %r26, %r28; xor.b32 %r26, %r26, 0x80808080; mov.b32 %q" + std::to_string(qlo) + ", %r26;\n";
            p += "    shl.b32 %r26, %r29, 3; and.b32 %r26, %r26, 0x18181818; add.u32 %r26, %r26, %r28; xor.b32 %r26, %r26, 0x80808080; mov.b32 %q" + std::to_string(qhi) + ", %r26;\n";
        }
        p += "\nL_do_dots:\n";
        for (int t = 0; t < max_t; ++t) {
            if (t > 0) {
                p += "    setp.le.u32 %p3, %r9, " + std::to_string(t) + ";\n";
                p += "    @%p3 bra L_tok_done;\n";
            }
            p += "    ld.global.nc.u32 %r30, [%rd4 + " + std::to_string(32 + 4 * t) + "];\n";
            p += "    mul.lo.u32 %r31, %r30, %r10;\n";
            p += "    mad.lo.u32 %r31, %r11, 48, %r31;\n";
            p += "    cvt.u64.u32 %rd10, %r31;\n";
            p += "    add.u64 %rd10, %rd1, %rd10;\n";
            p += "    ld.global.nc.f32 %f1, [%rd10];\n";
            p += "    ld.global.nc.v4.s32 {%q8,  %q9,  %q10, %q11}, [%rd10 + 16];\n";
            p += "    ld.global.nc.v4.s32 {%q12, %q13, %q14, %q15}, [%rd10 + 32];\n";
            p += "    mov.s32 %a2, 0;\n";
            p += "    dp4a.s32.s32 %a2, %q0, %q8,  %a2;\n";
            p += "    dp4a.s32.s32 %a2, %q1, %q9,  %a2;\n";
            p += "    dp4a.s32.s32 %a2, %q2, %q10, %a2;\n";
            p += "    dp4a.s32.s32 %a2, %q3, %q11, %a2;\n";
            p += "    mov.s32 %a3, 0;\n";
            p += "    dp4a.s32.s32 %a3, %q4, %q12, %a3;\n";
            p += "    dp4a.s32.s32 %a3, %q5, %q13, %a3;\n";
            p += "    dp4a.s32.s32 %a3, %q6, %q14, %a3;\n";
            p += "    dp4a.s32.s32 %a3, %q7, %q15, %a3;\n";
            p += "    mul.lo.s32 %a2, %a2, %a0;\n";
            p += "    mad.lo.s32 %a2, %a3, %a1, %a2;\n";
            p += "    cvt.rn.f32.s32 %f2, %a2;\n";
            p += "    mul.rn.f32 %f3, %f0, %f1;\n";
            p += "    fma.rn.f32 %acc" + std::to_string(t) + ", %f3, %f2, %acc" + std::to_string(t) + ";\n";
        }
        p += R"PTX(
L_tok_done:
    add.u32 %r11, %r11, 32;
    bra L_kb_loop;

L_kb_done:
    setp.eq.u32 %p5, %r5, 0;
)PTX";
        for (int t = 0; t < max_t; ++t) {
            if (t > 0) {
                p += "    setp.le.u32 %p4, %r9, " + std::to_string(t) + ";\n";
                p += "    @%p4 ret;\n";
            }
            const std::string a = "%acc" + std::to_string(t);
            p += "    mov.b32 %r34, " + a + "; shfl.sync.bfly.b32 %r35, %r34, 16, 0x1f, 0xffffffff; mov.b32 %f4, %r35; add.rn.f32 " + a + ", " + a + ", %f4;\n";
            p += "    mov.b32 %r34, " + a + "; shfl.sync.bfly.b32 %r35, %r34, 8,  0x1f, 0xffffffff; mov.b32 %f4, %r35; add.rn.f32 " + a + ", " + a + ", %f4;\n";
            p += "    mov.b32 %r34, " + a + "; shfl.sync.bfly.b32 %r35, %r34, 4,  0x1f, 0xffffffff; mov.b32 %f4, %r35; add.rn.f32 " + a + ", " + a + ", %f4;\n";
            p += "    mov.b32 %r34, " + a + "; shfl.sync.bfly.b32 %r35, %r34, 2,  0x1f, 0xffffffff; mov.b32 %f4, %r35; add.rn.f32 " + a + ", " + a + ", %f4;\n";
            p += "    mov.b32 %r34, " + a + "; shfl.sync.bfly.b32 %r35, %r34, 1,  0x1f, 0xffffffff; mov.b32 %f4, %r35; add.rn.f32 " + a + ", " + a + ", %f4;\n";
            p += "    ld.global.nc.u32 %r32, [%rd4 + " + std::to_string(64 + 4 * t) + "];\n";
            p += "    mad.lo.u32 %r33, %r32, %r0, %r7;\n";
            p += "    mul.wide.u32 %rd11, %r33, 4; add.u64 %rd11, %rd3, %rd11;\n";
            p += "    @%p5 st.global.f32 [%rd11], " + a + ";\n";
        }
        p += "    ret;\n}\n";
    };

    emit_uber("iq_gemv_uber_t1", 1);
    emit_uber("iq_gemv_uber_t2", 2);
    emit_uber("iq_gemv_uber_t4", 4);
    emit_uber("iq_gemv_uber_t8", 8);
    return p;
}

}  // namespace maya::ds4::quadro
