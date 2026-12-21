// src/ds4/ds4_iq1m_zen5_asm.S
// Hand-crafted x86-64 Zen 5 AVX-512 VNNI + VPOPCNTDQ + BMI2 assembly kernels for
// IQ1_M (GGML_TYPE_IQ1_M = 29) and IQ2_XS (GGML_TYPE_IQ2_XS = 17).
// Windows x64 ABI, Intel syntax, assembled by Clang/LLVM.
//
// Zen 5 microarchitecture tuning (100% bit-exact with ggml-cpu):
//   1. Shuffle-port-free, gather-free L1D broadcast+blend load tree
//      (vbroadcastsd + vpblendd + vinserti64x4): zero vpgatherdq, zero vpinsrq,
//      runs purely on load pipes + 4-wide ALU blend ports with depth-2 shift chains.
//   2. Single-permute scale reuse in IQ1_M: computes y_sum = vpmaddubsw(1, y) ONCE per
//      64-element chunk shared across Row A & Row B, then reuses the single vpermw scale
//      register in-place via masked vpsubw{k2} (cuts permute port pressure by 2.5x).
//   3. All 4 chunk scale-index vectors kept register-resident (zero index math in loop).
//   4. Single-instruction BMI2 pext extracts IQ1_M's split 16-bit F16 block scale dh.
//   5. AVX-512 VNNI vpdpwssd fuses vpmaddwd + vpaddd on every accumulator.
//   6. 2-row simultaneous unrolling + full j=0..3 unrolling + 2048B/2112B dual-line prefetch.

.intel_syntax noprefix

// Load 8 uint64_t entries from [r14 + idx*8] using shuffle-free vbroadcastsd + vpblendd.
// p1 holds 4 x 16-bit indices; p2 holds 4 x 16-bit indices (both clobbered along with rax, rdx).
// Uses ymm10..ymm15 as scratch -> writes z_dst.
.macro LOAD_GRID8_PDEP z_dst, p1, p1w, p2, p2w
    // Low 256 bits from p1 -> ymm10 (depth-2 shift chain)
    movzx eax, \p1w
    mov rdx, \p1
    shr \p1, 16
    vbroadcastsd ymm10, qword ptr [r14 + rax*8]
    shr rdx, 32
    movzx eax, \p1w
    vbroadcastsd ymm11, qword ptr [r14 + rax*8]
    movzx eax, dx
    shr rdx, 16
    vpblendd ymm10, ymm10, ymm11, 0x0C
    vbroadcastsd ymm12, qword ptr [r14 + rax*8]
    vbroadcastsd ymm13, qword ptr [r14 + rdx*8]
    vpblendd ymm12, ymm12, ymm13, 0xC0
    vpblendd ymm10, ymm10, ymm12, 0xF0

    // High 256 bits from p2 -> ymm14 (depth-2 shift chain)
    movzx eax, \p2w
    mov rdx, \p2
    shr \p2, 16
    vbroadcastsd ymm14, qword ptr [r14 + rax*8]
    shr rdx, 32
    movzx eax, \p2w
    vbroadcastsd ymm15, qword ptr [r14 + rax*8]
    movzx eax, dx
    shr rdx, 16
    vpblendd ymm14, ymm14, ymm15, 0x0C
    vbroadcastsd ymm11, qword ptr [r14 + rax*8]
    vbroadcastsd ymm13, qword ptr [r14 + rdx*8]
    vpblendd ymm11, ymm11, ymm13, 0xC0
    vpblendd ymm14, ymm14, ymm11, 0xF0

    vinserti64x4 \z_dst, zmm10, ymm14, 1
.endm

// Load 8 uint64_t entries from [r14 + (u16[k] & 511)*8] for IQ2_XS directly from [base + off].
// Zero shift dependencies, zero gather, zero shuffle port! Clobbers rax, rcx, ymm10..ymm15.
.macro LOAD_GRID8_IQ2XS z_dst, base, off
    movzx eax, word ptr [\base + \off + 0]
    and eax, 511
    movzx ecx, word ptr [\base + \off + 2]
    and ecx, 511
    vbroadcastsd ymm10, qword ptr [r14 + rax*8]
    vbroadcastsd ymm11, qword ptr [r14 + rcx*8]
    movzx eax, word ptr [\base + \off + 4]
    and eax, 511
    movzx ecx, word ptr [\base + \off + 6]
    and ecx, 511
    vpblendd ymm10, ymm10, ymm11, 0x0C
    vbroadcastsd ymm12, qword ptr [r14 + rax*8]
    vbroadcastsd ymm13, qword ptr [r14 + rcx*8]
    movzx eax, word ptr [\base + \off + 8]
    and eax, 511
    movzx ecx, word ptr [\base + \off + 10]
    and ecx, 511
    vpblendd ymm12, ymm12, ymm13, 0xC0
    vpblendd ymm10, ymm10, ymm12, 0xF0

    vbroadcastsd ymm14, qword ptr [r14 + rax*8]
    vbroadcastsd ymm15, qword ptr [r14 + rcx*8]
    movzx eax, word ptr [\base + \off + 12]
    and eax, 511
    movzx ecx, word ptr [\base + \off + 14]
    and ecx, 511
    vpblendd ymm14, ymm14, ymm15, 0x0C
    vbroadcastsd ymm11, qword ptr [r14 + rax*8]
    vbroadcastsd ymm13, qword ptr [r14 + rcx*8]
    vpblendd ymm11, ymm11, ymm13, 0xC0
    vpblendd ymm14, ymm14, ymm11, 0xF0

    vinserti64x4 \z_dst, zmm10, ymm14, 1
.endm

// One IQ1_M chunk (64 elements) for a row:
//   base = blk ptr, qsoff = 8*j, qhoff = 32 + 4*j, sc_idx = preloaded zmm,
//   scw_z = zmm scw, acc = zmm acc, acd = zmm acd, yv = zmm4, ysum = zmm20 (shared across rows!)
//   r10 = 0x00ff00ff00ff00ff, r11 = 0x0f000f000f000f00, r9d = scratch for qh
.macro IQ1M_CHUNK base, qsoff, qhoff, sc_idx, scw_z, acc, acd
    mov r9d, dword ptr [\base + \qhoff]
    mov eax, dword ptr [\base + \qsoff]
    pdep rcx, rax, r10
    mov eax, r9d
    and eax, 0x7777
    pdep rax, rax, r11
    or rcx, rax                                 // rcx = p1

    mov eax, dword ptr [\base + \qsoff + 4]
    pdep rbp, rax, r10
    mov eax, r9d
    shr eax, 16
    and eax, 0x7777
    pdep rax, rax, r11
    or rbp, rax                                 // rbp = p2

    // Issue all 8 L1D grid loads FIRST (overlaps completely with k2 BMI2 math below!)
    LOAD_GRID8_PDEP zmm28, rcx, cx, rbp, bp

    // 32-bit delta sign mask k2 = _pdep_u32(_pext_u32(h, 0x88888888), 0x11111111) * 15
    mov eax, 0x88888888
    pext eax, r9d, eax
    mov edx, 0x11111111
    pdep eax, eax, edx
    lea edx, [rax + rax*4]
    lea eax, [rdx + rdx*2]
    kmovd k2, eax

    vpabsb zmm29, zmm28
    vpmovb2m k1, zmm28
    vmovdqa64 zmm30, zmm4
    vpsubb zmm30{k1}, zmm16, zmm4
    vpmaddubsw zmm29, zmm29, zmm30
    vpermw zmm30, \sc_idx, \scw_z
    vpdpwssd \acc, zmm29, zmm30
    vpsubw zmm30{k2}, zmm16, zmm30
    vpdpwssd \acd, zmm20, zmm30
.endm

// One IQ2_XS chunk (64 elements) for a row:
//   base = blk ptr, qoff = 2 + 16*j, sc_idx = preloaded zmm, scw_z = zmm, acc = zmm, yv = zmm4
.macro IQ2XS_CHUNK base, qoff, sc_idx, scw_z, acc
    vpmovzxwd ymm27, xmmword ptr [\base + \qoff]
    vpsrld ymm27, ymm27, 9
    vpopcntd ymm28, ymm27
    vpslld ymm28, ymm28, 7
    vpord ymm27, ymm27, ymm28
    vpmovdb xmm27, ymm27
    vmovq rax, xmm27
    kmovq k1, rax
    LOAD_GRID8_IQ2XS zmm28, \base, \qoff
    vmovdqa64 zmm30, zmm4
    vpsubb zmm30{k1}, zmm16, zmm4
    vpmaddubsw zmm28, zmm28, zmm30
    vpermw zmm30, \sc_idx, \scw_z
    vpdpwssd \acc, zmm28, zmm30
.endm

.section .rdata, "dr"
.p2align 6
.Lshift0369:
    .quad 0, 3, 6, 9
.Lstep_idx32_0:
    .short 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4
    .short 8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12
.Liq2xs_idx0:
    .short 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
    .short 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
.Lmask7_16:
    .short 7
.Lone16:
    .short 1
.Lone8:
    .byte 1
.Lmask15_16:
    .short 15
.Lfour16:
    .short 4
.Liq1m_delta:
    .long 0x3e000000    // 0.125f

.section .text
.globl ds4_iq1m_nt1_zen5_asm
.p2align 5

// void ds4_iq1m_nt1_zen5_asm(
//   rcx: const uint8_t* w,
//   rdx: size_t rb,
//   r8d: int nb,
//   r9:  const void* y,
//   [rsp+40]: float* out,
//   [rsp+48]: int nrows,
//   [rsp+56]: const uint64_t* grid,
//   [rsp+64]: int use_fma)
ds4_iq1m_nt1_zen5_asm:
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 216                // 8*8 + 216 + 8 = 288 (16-byte aligned)
                                // [rsp+0..159]: saved xmm6..xmm15
                                // [rsp+160]:    use_fma
                                // [rsp+168]:    nrows_left
                                // [rsp+176]:    out_ptr
                                // [rsp+184]:    y_base
                                // [rsp+192]:    pext_dh_mask
    vmovdqa [rsp + 0],   xmm6
    vmovdqa [rsp + 16],  xmm7
    vmovdqa [rsp + 32],  xmm8
    vmovdqa [rsp + 48],  xmm9
    vmovdqa [rsp + 64],  xmm10
    vmovdqa [rsp + 80],  xmm11
    vmovdqa [rsp + 96],  xmm12
    vmovdqa [rsp + 112], xmm13
    vmovdqa [rsp + 128], xmm14
    vmovdqa [rsp + 144], xmm15

    // Incoming stack args at rsp + 216 + 64 + 40 = rsp + 320:
    //   out     = [rsp + 320]
    //   nrows   = [rsp + 328]
    //   grid    = [rsp + 336]
    //   use_fma = [rsp + 344]
    mov rax, [rsp + 320]
    mov [rsp + 176], rax
    mov eax, dword ptr [rsp + 328]
    mov dword ptr [rsp + 168], eax
    mov r14, [rsp + 336]
    mov eax, dword ptr [rsp + 344]
    mov dword ptr [rsp + 160], eax
    mov [rsp + 184], r9

    mov rax, 0xF000F000F000F000
    mov [rsp + 192], rax

    mov r12, rcx
    mov r13, rdx
    mov r15d, r8d
    test r15d, r15d
    jle .Ldone
    cmp dword ptr [rsp + 168], 0
    jle .Ldone

    vpxord zmm16, zmm16, zmm16
    vmovdqu64 ymm17, ymmword ptr [rip + .Lshift0369]
    vpbroadcastw ymm18, word ptr [rip + .Lmask7_16]
    vpbroadcastw zmm19, word ptr [rip + .Lone16]
    vpbroadcastb zmm21, byte ptr [rip + .Lone8]

    // Preload all 4 chunk scale-index ZMMs once outside the loop
    vmovdqu64 zmm22, zmmword ptr [rip + .Lstep_idx32_0]
    vpaddw zmm23, zmm22, zmm19
    vpaddw zmm24, zmm23, zmm19
    vpaddw zmm27, zmm24, zmm19

    mov r10, 0x00ff00ff00ff00ff
    mov r11, 0x0f000f000f000f00

// =========================================================================
// 2-ROW UNROLLED LOOP (IQ1_M, single-permute Zen 5 VNNI)
// =========================================================================
.Lrow2_loop:
    cmp dword ptr [rsp + 168], 2
    jl .Lrow1_check

    mov rbx, r12
    lea rsi, [r12 + r13]
    mov rdi, [rsp + 184]
    mov r8d, r15d

    vxorps ymm0, ymm0, ymm0     // accf_A
    vxorps ymm1, ymm1, ymm1     // accd_A
    vxorps ymm6, ymm6, ymm6     // accf_B
    vxorps ymm7, ymm7, ymm7     // accd_B

.p2align 4
.Lblk2_loop:
    prefetcht0 [rbx + 2048]
    prefetcht0 [rbx + 2112]
    prefetcht0 [rsi + 2048]
    prefetcht0 [rsi + 2112]

    // scw_A -> ymm25, scw_B -> ymm26
    vpbroadcastq ymm25, qword ptr [rbx + 48]
    vpsrlvq ymm25, ymm25, ymm17
    vpandd ymm25, ymm25, ymm18
    vpaddw ymm25, ymm25, ymm25
    vpaddw ymm25, ymm25, ymm19

    vpbroadcastq ymm26, qword ptr [rsi + 48]
    vpsrlvq ymm26, ymm26, ymm17
    vpandd ymm26, ymm26, ymm18
    vpaddw ymm26, ymm26, ymm26
    vpaddw ymm26, ymm26, ymm19

    vpxord zmm2, zmm2, zmm2     // acc_A
    vpxord zmm3, zmm3, zmm3     // acd_A
    vpxord zmm8, zmm8, zmm8     // acc_B
    vpxord zmm9, zmm9, zmm9     // acd_B

    // -------- j = 0 --------
    vmovdqu64 zmm4, zmmword ptr [rdi + 4]
    vpmaddubsw zmm20, zmm21, zmm4               // ysum shared by Row A & Row B!
    IQ1M_CHUNK rbx, 0, 32, zmm22, zmm25, zmm2, zmm3
    IQ1M_CHUNK rsi, 0, 32, zmm22, zmm26, zmm8, zmm9

    // -------- j = 1 --------
    vmovdqu64 zmm4, zmmword ptr [rdi + 68]
    vpmaddubsw zmm20, zmm21, zmm4
    IQ1M_CHUNK rbx, 8, 36, zmm23, zmm25, zmm2, zmm3
    IQ1M_CHUNK rsi, 8, 36, zmm23, zmm26, zmm8, zmm9

    // -------- j = 2 --------
    vmovdqu64 zmm4, zmmword ptr [rdi + 132]
    vpmaddubsw zmm20, zmm21, zmm4
    IQ1M_CHUNK rbx, 16, 40, zmm24, zmm25, zmm2, zmm3
    IQ1M_CHUNK rsi, 16, 40, zmm24, zmm26, zmm8, zmm9

    // -------- j = 3 --------
    vmovdqu64 zmm4, zmmword ptr [rdi + 196]
    vpmaddubsw zmm20, zmm21, zmm4
    IQ1M_CHUNK rbx, 24, 44, zmm27, zmm25, zmm2, zmm3
    IQ1M_CHUNK rsi, 24, 44, zmm27, zmm26, zmm8, zmm9

    // -------- Block Epilogue --------
    vmovss xmm4, dword ptr [rdi + 0]
    mov rbp, [rsp + 192]

    mov rax, qword ptr [rbx + 48]
    pext rax, rax, rbp
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmulss xmm5, xmm4, xmm5
    vbroadcastss ymm5, xmm5
    vextracti64x4 ymm28, zmm2, 1
    vpaddd ymm2, ymm2, ymm28
    vcvtdq2ps ymm2, ymm2
    vfmadd231ps ymm0, ymm5, ymm2
    vextracti64x4 ymm29, zmm3, 1
    vpaddd ymm3, ymm3, ymm29
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm1, ymm5, ymm3

    mov rax, qword ptr [rsi + 48]
    pext rax, rax, rbp
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmulss xmm5, xmm4, xmm5
    vbroadcastss ymm5, xmm5
    vextracti64x4 ymm28, zmm8, 1
    vpaddd ymm8, ymm8, ymm28
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm6, ymm5, ymm8
    vextracti64x4 ymm29, zmm9, 1
    vpaddd ymm9, ymm9, ymm29
    vcvtdq2ps ymm9, ymm9
    vfmadd231ps ymm7, ymm5, ymm9

    add rbx, 56
    add rsi, 56
    add rdi, 292
    dec r8d
    jnz .Lblk2_loop

    mov rbp, [rsp + 176]
    vmovss xmm29, dword ptr [rip + .Liq1m_delta]
    mov eax, dword ptr [rsp + 160]

    vextractf128 xmm2, ymm0, 1
    vaddps xmm2, xmm2, xmm0
    vmovhlps xmm4, xmm2, xmm2
    vaddps xmm2, xmm2, xmm4
    vmovshdup xmm4, xmm2
    vaddss xmm2, xmm2, xmm4

    vextractf128 xmm3, ymm1, 1
    vaddps xmm3, xmm3, xmm1
    vmovhlps xmm4, xmm3, xmm3
    vaddps xmm3, xmm3, xmm4
    vmovshdup xmm4, xmm3
    vaddss xmm3, xmm3, xmm4

    vextractf128 xmm8, ymm6, 1
    vaddps xmm8, xmm8, xmm6
    vmovhlps xmm4, xmm8, xmm8
    vaddps xmm8, xmm8, xmm4
    vmovshdup xmm4, xmm8
    vaddss xmm8, xmm8, xmm4

    vextractf128 xmm9, ymm7, 1
    vaddps xmm9, xmm9, xmm7
    vmovhlps xmm4, xmm9, xmm9
    vaddps xmm9, xmm9, xmm4
    vmovshdup xmm4, xmm9
    vaddss xmm9, xmm9, xmm4

    test eax, eax
    jz .Lrow2_nofma
    vfmadd231ss xmm2, xmm29, xmm3
    vfmadd231ss xmm8, xmm29, xmm9
    jmp .Lrow2_store
.Lrow2_nofma:
    vmulss xmm3, xmm29, xmm3
    vaddss xmm2, xmm2, xmm3
    vmulss xmm9, xmm29, xmm9
    vaddss xmm8, xmm8, xmm9
.Lrow2_store:
    vmovss dword ptr [rbp + 0], xmm2
    vmovss dword ptr [rbp + 4], xmm8
    add rbp, 8
    mov [rsp + 176], rbp

    lea r12, [r12 + r13*2]
    sub dword ptr [rsp + 168], 2
    jmp .Lrow2_loop

// =========================================================================
// 1-ROW TAIL (IQ1_M)
// =========================================================================
.Lrow1_check:
    cmp dword ptr [rsp + 168], 1
    jl .Ldone

    mov rbx, r12
    mov rdi, [rsp + 184]
    mov r8d, r15d
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1

.p2align 4
.Lblk1_loop:
    prefetcht0 [rbx + 2048]
    prefetcht0 [rbx + 2112]
    vpbroadcastq ymm25, qword ptr [rbx + 48]
    vpsrlvq ymm25, ymm25, ymm17
    vpandd ymm25, ymm25, ymm18
    vpaddw ymm25, ymm25, ymm25
    vpaddw ymm25, ymm25, ymm19

    vpxord zmm2, zmm2, zmm2
    vpxord zmm3, zmm3, zmm3

    vmovdqu64 zmm4, zmmword ptr [rdi + 4]
    vpmaddubsw zmm20, zmm21, zmm4
    IQ1M_CHUNK rbx, 0, 32, zmm22, zmm25, zmm2, zmm3

    vmovdqu64 zmm4, zmmword ptr [rdi + 68]
    vpmaddubsw zmm20, zmm21, zmm4
    IQ1M_CHUNK rbx, 8, 36, zmm23, zmm25, zmm2, zmm3

    vmovdqu64 zmm4, zmmword ptr [rdi + 132]
    vpmaddubsw zmm20, zmm21, zmm4
    IQ1M_CHUNK rbx, 16, 40, zmm24, zmm25, zmm2, zmm3

    vmovdqu64 zmm4, zmmword ptr [rdi + 196]
    vpmaddubsw zmm20, zmm21, zmm4
    IQ1M_CHUNK rbx, 24, 44, zmm27, zmm25, zmm2, zmm3

    vmovss xmm4, dword ptr [rdi + 0]
    mov rbp, [rsp + 192]
    mov rax, qword ptr [rbx + 48]
    pext rax, rax, rbp
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmulss xmm5, xmm4, xmm5
    vbroadcastss ymm5, xmm5
    vextracti64x4 ymm28, zmm2, 1
    vpaddd ymm2, ymm2, ymm28
    vcvtdq2ps ymm2, ymm2
    vfmadd231ps ymm0, ymm5, ymm2
    vextracti64x4 ymm29, zmm3, 1
    vpaddd ymm3, ymm3, ymm29
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm1, ymm5, ymm3

    add rbx, 56
    add rdi, 292
    dec r8d
    jnz .Lblk1_loop

    mov rbp, [rsp + 176]
    vmovss xmm29, dword ptr [rip + .Liq1m_delta]
    mov eax, dword ptr [rsp + 160]

    vextractf128 xmm2, ymm0, 1
    vaddps xmm2, xmm2, xmm0
    vmovhlps xmm4, xmm2, xmm2
    vaddps xmm2, xmm2, xmm4
    vmovshdup xmm4, xmm2
    vaddss xmm2, xmm2, xmm4

    vextractf128 xmm3, ymm1, 1
    vaddps xmm3, xmm3, xmm1
    vmovhlps xmm4, xmm3, xmm3
    vaddps xmm3, xmm3, xmm4
    vmovshdup xmm4, xmm3
    vaddss xmm3, xmm3, xmm4

    test eax, eax
    jz .Lrow1_nofma
    vfmadd231ss xmm2, xmm29, xmm3
    jmp .Lrow1_store
.Lrow1_nofma:
    vmulss xmm3, xmm29, xmm3
    vaddss xmm2, xmm2, xmm3
.Lrow1_store:
    vmovss dword ptr [rbp], xmm2

.Ldone:
    vmovdqa xmm6,  [rsp + 0]
    vmovdqa xmm7,  [rsp + 16]
    vmovdqa xmm8,  [rsp + 32]
    vmovdqa xmm9,  [rsp + 48]
    vmovdqa xmm10, [rsp + 64]
    vmovdqa xmm11, [rsp + 80]
    vmovdqa xmm12, [rsp + 96]
    vmovdqa xmm13, [rsp + 112]
    vmovdqa xmm14, [rsp + 128]
    vmovdqa xmm15, [rsp + 144]
    vzeroupper
    add rsp, 216
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    ret

// =========================================================================
// IQ2_XS (17) — fully unrolled j=0..3 + preloaded indices + broadcast+blend + VNNI
// =========================================================================
.globl ds4_iq2xs_nt1_zen5_asm
.p2align 5

ds4_iq2xs_nt1_zen5_asm:
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 184                // 8*8 + 184 + 8 = 256 (16-byte aligned)
                                // [rsp+0..159]: saved xmm6..xmm15
                                // [rsp+160]:    nrows_left
                                // [rsp+168]:    out_ptr
                                // [rsp+176]:    y_base
    vmovdqa [rsp + 0],   xmm6
    vmovdqa [rsp + 16],  xmm7
    vmovdqa [rsp + 32],  xmm8
    vmovdqa [rsp + 48],  xmm9
    vmovdqa [rsp + 64],  xmm10
    vmovdqa [rsp + 80],  xmm11
    vmovdqa [rsp + 96],  xmm12
    vmovdqa [rsp + 112], xmm13
    vmovdqa [rsp + 128], xmm14
    vmovdqa [rsp + 144], xmm15

    // Incoming stack args at rsp + 184 + 64 + 40 = rsp + 288:
    //   out   = [rsp + 288]
    //   nrows = [rsp + 296]
    //   grid  = [rsp + 304]
    mov rax, [rsp + 288]
    mov [rsp + 168], rax
    mov eax, dword ptr [rsp + 296]
    mov dword ptr [rsp + 160], eax
    mov r14, [rsp + 304]
    mov [rsp + 176], r9

    mov r12, rcx
    mov r13, rdx
    mov r15d, r8d
    test r15d, r15d
    jle .L2xs_done
    test eax, eax
    jle .L2xs_done

    vpxord zmm16, zmm16, zmm16
    vpbroadcastw xmm18, word ptr [rip + .Lmask15_16]
    vpbroadcastw ymm19, word ptr [rip + .Lone16]
    vpbroadcastw zmm20, word ptr [rip + .Lfour16]

    // Preload all 4 chunk scale-index ZMMs once outside the loop
    vmovdqu64 zmm21, zmmword ptr [rip + .Liq2xs_idx0]
    vpaddw zmm22, zmm21, zmm20
    vpaddw zmm23, zmm22, zmm20
    vpaddw zmm24, zmm23, zmm20
    vmovss xmm31, dword ptr [rip + .Liq1m_delta]

.L2xs_row2_loop:
    cmp dword ptr [rsp + 160], 2
    jl .L2xs_row1_check

    mov rbx, r12
    lea rsi, [r12 + r13]
    mov rdi, [rsp + 176]
    mov r8d, r15d
    vxorps ymm0, ymm0, ymm0
    vxorps ymm6, ymm6, ymm6

.p2align 4
.L2xs_blk2_loop:
    prefetcht0 [rbx + 2048]
    prefetcht0 [rbx + 2112]
    prefetcht0 [rsi + 2048]
    prefetcht0 [rsi + 2112]

    vpmovzxbw xmm25, qword ptr [rbx + 66]
    vpandd xmm27, xmm25, xmm18
    vpsrlw xmm25, xmm25, 4
    vpunpcklwd xmm28, xmm27, xmm25
    vpunpckhwd xmm29, xmm27, xmm25
    vinserti32x4 ymm25, ymm28, xmm29, 1
    vpaddw ymm25, ymm25, ymm25
    vpaddw ymm25, ymm25, ymm19

    vpmovzxbw xmm26, qword ptr [rsi + 66]
    vpandd xmm27, xmm26, xmm18
    vpsrlw xmm26, xmm26, 4
    vpunpcklwd xmm28, xmm27, xmm26
    vpunpckhwd xmm29, xmm27, xmm26
    vinserti32x4 ymm26, ymm28, xmm29, 1
    vpaddw ymm26, ymm26, ymm26
    vpaddw ymm26, ymm26, ymm19

    vpxord zmm2, zmm2, zmm2
    vpxord zmm8, zmm8, zmm8

    // j = 0
    vmovdqu64 zmm4, zmmword ptr [rdi + 4]
    IQ2XS_CHUNK rbx, 2, zmm21, zmm25, zmm2
    IQ2XS_CHUNK rsi, 2, zmm21, zmm26, zmm8

    // j = 1
    vmovdqu64 zmm4, zmmword ptr [rdi + 68]
    IQ2XS_CHUNK rbx, 18, zmm22, zmm25, zmm2
    IQ2XS_CHUNK rsi, 18, zmm22, zmm26, zmm8

    // j = 2
    vmovdqu64 zmm4, zmmword ptr [rdi + 132]
    IQ2XS_CHUNK rbx, 34, zmm23, zmm25, zmm2
    IQ2XS_CHUNK rsi, 34, zmm23, zmm26, zmm8

    // j = 3
    vmovdqu64 zmm4, zmmword ptr [rdi + 196]
    IQ2XS_CHUNK rbx, 50, zmm24, zmm25, zmm2
    IQ2XS_CHUNK rsi, 50, zmm24, zmm26, zmm8

    vmovss xmm4, dword ptr [rdi + 0]

    movzx eax, word ptr [rbx + 0]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmulss xmm5, xmm5, xmm4
    vbroadcastss ymm5, xmm5
    vextracti64x4 ymm27, zmm2, 1
    vpaddd ymm2, ymm2, ymm27
    vcvtdq2ps ymm2, ymm2
    vfmadd231ps ymm0, ymm5, ymm2

    movzx eax, word ptr [rsi + 0]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmulss xmm5, xmm5, xmm4
    vbroadcastss ymm5, xmm5
    vextracti64x4 ymm27, zmm8, 1
    vpaddd ymm8, ymm8, ymm27
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm6, ymm5, ymm8

    add rbx, 74
    add rsi, 74
    add rdi, 292
    dec r8d
    jnz .L2xs_blk2_loop

    mov rbp, [rsp + 168]
    vextractf128 xmm2, ymm0, 1
    vaddps xmm2, xmm2, xmm0
    vmovhlps xmm4, xmm2, xmm2
    vaddps xmm2, xmm2, xmm4
    vmovshdup xmm4, xmm2
    vaddss xmm2, xmm2, xmm4
    vmulss xmm2, xmm2, xmm31

    vextractf128 xmm7, ymm6, 1
    vaddps xmm7, xmm7, xmm6
    vmovhlps xmm4, xmm7, xmm7
    vaddps xmm7, xmm7, xmm4
    vmovshdup xmm4, xmm7
    vaddss xmm7, xmm7, xmm4
    vmulss xmm7, xmm7, xmm31

    vmovss dword ptr [rbp + 0], xmm2
    vmovss dword ptr [rbp + 4], xmm7
    add rbp, 8
    mov [rsp + 168], rbp

    lea r12, [r12 + r13*2]
    sub dword ptr [rsp + 160], 2
    jmp .L2xs_row2_loop

.L2xs_row1_check:
    cmp dword ptr [rsp + 160], 1
    jl .L2xs_done

    mov rbx, r12
    mov rdi, [rsp + 176]
    mov r8d, r15d
    vxorps ymm0, ymm0, ymm0

.p2align 4
.L2xs_blk1_loop:
    prefetcht0 [rbx + 2048]
    prefetcht0 [rbx + 2112]
    vpmovzxbw xmm25, qword ptr [rbx + 66]
    vpandd xmm27, xmm25, xmm18
    vpsrlw xmm25, xmm25, 4
    vpunpcklwd xmm28, xmm27, xmm25
    vpunpckhwd xmm29, xmm27, xmm25
    vinserti32x4 ymm25, ymm28, xmm29, 1
    vpaddw ymm25, ymm25, ymm25
    vpaddw ymm25, ymm25, ymm19

    vpxord zmm2, zmm2, zmm2

    vmovdqu64 zmm4, zmmword ptr [rdi + 4]
    IQ2XS_CHUNK rbx, 2, zmm21, zmm25, zmm2

    vmovdqu64 zmm4, zmmword ptr [rdi + 68]
    IQ2XS_CHUNK rbx, 18, zmm22, zmm25, zmm2

    vmovdqu64 zmm4, zmmword ptr [rdi + 132]
    IQ2XS_CHUNK rbx, 34, zmm23, zmm25, zmm2

    vmovdqu64 zmm4, zmmword ptr [rdi + 196]
    IQ2XS_CHUNK rbx, 50, zmm24, zmm25, zmm2

    vmovss xmm4, dword ptr [rdi + 0]
    movzx eax, word ptr [rbx + 0]
    vmovd xmm5, eax
    vcvtph2ps xmm5, xmm5
    vmulss xmm5, xmm5, xmm4
    vbroadcastss ymm5, xmm5
    vextracti64x4 ymm27, zmm2, 1
    vpaddd ymm2, ymm2, ymm27
    vcvtdq2ps ymm2, ymm2
    vfmadd231ps ymm0, ymm5, ymm2

    add rbx, 74
    add rdi, 292
    dec r8d
    jnz .L2xs_blk1_loop

    mov rbp, [rsp + 168]
    vextractf128 xmm2, ymm0, 1
    vaddps xmm2, xmm2, xmm0
    vmovhlps xmm4, xmm2, xmm2
    vaddps xmm2, xmm2, xmm4
    vmovshdup xmm4, xmm2
    vaddss xmm2, xmm2, xmm4
    vmulss xmm2, xmm2, xmm31
    vmovss dword ptr [rbp], xmm2

.L2xs_done:
    vmovdqa xmm6,  [rsp + 0]
    vmovdqa xmm7,  [rsp + 16]
    vmovdqa xmm8,  [rsp + 32]
    vmovdqa xmm9,  [rsp + 48]
    vmovdqa xmm10, [rsp + 64]
    vmovdqa xmm11, [rsp + 80]
    vmovdqa xmm12, [rsp + 96]
    vmovdqa xmm13, [rsp + 112]
    vmovdqa xmm14, [rsp + 128]
    vmovdqa xmm15, [rsp + 144]
    vzeroupper
    add rsp, 184
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    ret
