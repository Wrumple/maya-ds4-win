// src/ds4/ds4_iq_mt_zen5_asm.S
// Multi-token (NT = 2, 3, 4) Zen 5 AVX-512 VNNI + VPOPCNTDQ + BMI2 assembly kernels
// for IQ1_M (GGML_TYPE_IQ1_M = 29) and IQ2_XS (GGML_TYPE_IQ2_XS = 17).
// Windows x64 ABI, Intel syntax, assembled by Clang/LLVM.
//
// Zero register spills, zero stack loads in inner block loop:
//   - All 4 token pointers (y0..y3) live in GPRs (rdi, rsi, r12, r13)
//   - All 4 chunk scale-index ZMMs live in zmm22..zmm25
//   - Depth-2 EVEX masked vbroadcastsd grid loader in zmm26..zmm31 (k3=0x2, k4=0x8, k5=0xC)
//   - Decodes each 56B/74B weight block ONCE and dots all NT tokens with vpdpwssd!

.intel_syntax noprefix

// Depth-2 EVEX shuffle-free 8x u64 grid load into zmm26 using ONLY ymm26..ymm30 + k3..k5 + rax, rdx.
// Precondition: k3=0x02, k4=0x08, k5=0x0C.
.macro LOAD_GRID8_PDEP_HI p1, p1w, p2, p2w
    movzx eax, \p1w
    mov rdx, \p1
    shr \p1, 16
    vbroadcastsd ymm26, qword ptr [r14 + rax*8]
    shr rdx, 32
    movzx eax, \p1w
    vbroadcastsd ymm26{k3}, qword ptr [r14 + rax*8]
    movzx eax, dx
    shr rdx, 16
    vbroadcastsd ymm28, qword ptr [r14 + rax*8]
    vbroadcastsd ymm28{k4}, qword ptr [r14 + rdx*8]
    vmovdqa64 ymm26{k5}, ymm28

    movzx eax, \p2w
    mov rdx, \p2
    shr \p2, 16
    vbroadcastsd ymm30, qword ptr [r14 + rax*8]
    shr rdx, 32
    movzx eax, \p2w
    vbroadcastsd ymm30{k3}, qword ptr [r14 + rax*8]
    movzx eax, dx
    shr rdx, 16
    vbroadcastsd ymm29, qword ptr [r14 + rax*8]
    vbroadcastsd ymm29{k4}, qword ptr [r14 + rdx*8]
    vmovdqa64 ymm30{k5}, ymm29

    vinserti64x4 zmm26, zmm26, ymm30, 1
.endm

// Depth-2 EVEX shuffle-free 8x u64 grid load for IQ2_XS into zmm26 using ONLY ymm26..ymm30 + k3..k5 + rax, rcx.
.macro LOAD_GRID8_IQ2XS_HI base, off
    movzx eax, word ptr [\base + \off + 0]
    and eax, 511
    movzx ecx, word ptr [\base + \off + 2]
    and ecx, 511
    vbroadcastsd ymm26, qword ptr [r14 + rax*8]
    vbroadcastsd ymm26{k3}, qword ptr [r14 + rcx*8]
    movzx eax, word ptr [\base + \off + 4]
    and eax, 511
    movzx ecx, word ptr [\base + \off + 6]
    and ecx, 511
    vbroadcastsd ymm28, qword ptr [r14 + rax*8]
    vbroadcastsd ymm28{k4}, qword ptr [r14 + rcx*8]
    movzx eax, word ptr [\base + \off + 8]
    and eax, 511
    movzx ecx, word ptr [\base + \off + 10]
    and ecx, 511
    vmovdqa64 ymm26{k5}, ymm28

    vbroadcastsd ymm30, qword ptr [r14 + rax*8]
    vbroadcastsd ymm30{k3}, qword ptr [r14 + rcx*8]
    movzx eax, word ptr [\base + \off + 12]
    and eax, 511
    movzx ecx, word ptr [\base + \off + 14]
    and ecx, 511
    vbroadcastsd ymm29, qword ptr [r14 + rax*8]
    vbroadcastsd ymm29{k4}, qword ptr [r14 + rcx*8]
    vmovdqa64 ymm30{k5}, ymm29

    vinserti64x4 zmm26, zmm26, ymm30, 1
.endm

// One 64-element IQ1_M chunk across NT tokens (2, 3, or 4)
.macro IQ1M_MT_CHUNK nt, qsoff, qhoff, yoff, sc_idx
    mov r9d, dword ptr [rbx + \qhoff]
    mov eax, dword ptr [rbx + \qsoff]
    pdep rcx, rax, r10
    mov eax, r9d
    and eax, 0x7777
    pdep rax, rax, r11
    or rcx, rax

    mov eax, dword ptr [rbx + \qsoff + 4]
    pdep rbp, rax, r10
    mov eax, r9d
    shr eax, 16
    and eax, 0x7777
    pdep rax, rax, r11
    or rbp, rax

    LOAD_GRID8_PDEP_HI rcx, cx, rbp, bp

    mov eax, 0x88888888
    pext eax, r9d, eax
    mov edx, 0x11111111
    pdep eax, eax, edx
    lea edx, [rax + rax*4]
    lea eax, [rdx + rdx*2]
    kmovd k2, eax

    vpmovb2m k1, zmm26
    vpabsb zmm26, zmm26
    vpermw zmm27, \sc_idx, zmm21
    vmovdqa64 zmm28, zmm27
    vpsubw zmm28{k2}, zmm16, zmm27

    // Token 0 (rdi -> zmm8, zmm12)
    vmovdqu64 zmm29, zmmword ptr [rdi + \yoff]
    vmovdqa64 zmm30, zmm29
    vpsubb zmm30{k1}, zmm16, zmm29
    vpmaddubsw zmm30, zmm26, zmm30
    vpdpwssd zmm8, zmm30, zmm27
    vpmaddubsw zmm31, zmm20, zmm29
    vpdpwssd zmm12, zmm31, zmm28

    // Token 1 (rsi -> zmm9, zmm13)
    vmovdqu64 zmm29, zmmword ptr [rsi + \yoff]
    vmovdqa64 zmm30, zmm29
    vpsubb zmm30{k1}, zmm16, zmm29
    vpmaddubsw zmm30, zmm26, zmm30
    vpdpwssd zmm9, zmm30, zmm27
    vpmaddubsw zmm31, zmm20, zmm29
    vpdpwssd zmm13, zmm31, zmm28

.if \nt >= 3
    // Token 2 (r12 -> zmm10, zmm14)
    vmovdqu64 zmm29, zmmword ptr [r12 + \yoff]
    vmovdqa64 zmm30, zmm29
    vpsubb zmm30{k1}, zmm16, zmm29
    vpmaddubsw zmm30, zmm26, zmm30
    vpdpwssd zmm10, zmm30, zmm27
    vpmaddubsw zmm31, zmm20, zmm29
    vpdpwssd zmm14, zmm31, zmm28
.endif

.if \nt >= 4
    // Token 3 (r13 -> zmm11, zmm15)
    vmovdqu64 zmm29, zmmword ptr [r13 + \yoff]
    vmovdqa64 zmm30, zmm29
    vpsubb zmm30{k1}, zmm16, zmm29
    vpmaddubsw zmm30, zmm26, zmm30
    vpdpwssd zmm11, zmm30, zmm27
    vpmaddubsw zmm31, zmm20, zmm29
    vpdpwssd zmm15, zmm31, zmm28
.endif
.endm

// Fold one token's IQ1_M block acc/acd into accf/accd
.macro IQ1M_FOLD_TOK yptr, acc_z, acc_y, acd_z, acd_y, accf_y, accd_y
    vmulss xmm27, xmm26, dword ptr [\yptr]
    vbroadcastss ymm27, xmm27
    vextracti64x4 ymm28, \acc_z, 1
    vpaddd \acc_y, \acc_y, ymm28
    vcvtdq2ps \acc_y, \acc_y
    vfmadd231ps \accf_y, ymm27, \acc_y
    vextracti64x4 ymm29, \acd_z, 1
    vpaddd \acd_y, \acd_y, ymm29
    vcvtdq2ps \acd_y, \acd_y
    vfmadd231ps \accd_y, ymm27, \acd_y
    add \yptr, 292
.endm

// Store one token's IQ1_M final scalar result
.macro IQ1M_STORE_TOK idx, accf_y, accf_x, accd_y, accd_x, lbl_pfx
    vextractf32x4 xmm26, \accf_y, 1
    vaddps xmm26, xmm26, \accf_x
    vmovhlps xmm28, xmm26, xmm26
    vaddps xmm26, xmm26, xmm28
    vmovshdup xmm28, xmm26
    vaddss xmm26, xmm26, xmm28

    vextractf32x4 xmm27, \accd_y, 1
    vaddps xmm27, xmm27, \accd_x
    vmovhlps xmm28, xmm27, xmm27
    vaddps xmm27, xmm27, xmm28
    vmovshdup xmm28, xmm27
    vaddss xmm27, xmm27, xmm28

    test r9d, r9d
    jz \lbl_pfx\()_nf_\idx
    vfmadd231ss xmm26, xmm29, xmm27
    jmp \lbl_pfx\()_st_\idx
\lbl_pfx\()_nf_\idx:
    vmulss xmm27, xmm29, xmm27
    vaddss xmm26, xmm26, xmm27
\lbl_pfx\()_st_\idx:
    mov rax, [rcx + 8*\idx]
    vmovss dword ptr [rax + rdx*4], xmm26
.endm

// One 64-element IQ2_XS chunk across NT tokens (2, 3, or 4)
.macro IQ2XS_MT_CHUNK nt, qoff, yoff, sc_idx
    vpmovzxwd ymm27, xmmword ptr [rbx + \qoff]
    vpsrld ymm27, ymm27, 9
    vpopcntd ymm28, ymm27
    vpslld ymm28, ymm28, 7
    vpord ymm27, ymm27, ymm28
    vpmovdb xmm27, ymm27
    vmovq rax, xmm27
    kmovq k1, rax

    LOAD_GRID8_IQ2XS_HI rbx, \qoff
    vpermw zmm27, \sc_idx, zmm21

    // Token 0 (rdi -> zmm8)
    vmovdqu64 zmm29, zmmword ptr [rdi + \yoff]
    vmovdqa64 zmm30, zmm29
    vpsubb zmm30{k1}, zmm16, zmm29
    vpmaddubsw zmm30, zmm26, zmm30
    vpdpwssd zmm8, zmm30, zmm27

    // Token 1 (rsi -> zmm9)
    vmovdqu64 zmm29, zmmword ptr [rsi + \yoff]
    vmovdqa64 zmm30, zmm29
    vpsubb zmm30{k1}, zmm16, zmm29
    vpmaddubsw zmm30, zmm26, zmm30
    vpdpwssd zmm9, zmm30, zmm27

.if \nt >= 3
    // Token 2 (r12 -> zmm10)
    vmovdqu64 zmm29, zmmword ptr [r12 + \yoff]
    vmovdqa64 zmm30, zmm29
    vpsubb zmm30{k1}, zmm16, zmm29
    vpmaddubsw zmm30, zmm26, zmm30
    vpdpwssd zmm10, zmm30, zmm27
.endif

.if \nt >= 4
    // Token 3 (r13 -> zmm11)
    vmovdqu64 zmm29, zmmword ptr [r13 + \yoff]
    vmovdqa64 zmm30, zmm29
    vpsubb zmm30{k1}, zmm16, zmm29
    vpmaddubsw zmm30, zmm26, zmm30
    vpdpwssd zmm11, zmm30, zmm27
.endif
.endm

.macro IQ2XS_FOLD_TOK yptr, acc_z, acc_y, accf_y
    vmulss xmm27, xmm26, dword ptr [\yptr]
    vbroadcastss ymm27, xmm27
    vextracti64x4 ymm28, \acc_z, 1
    vpaddd \acc_y, \acc_y, ymm28
    vcvtdq2ps \acc_y, \acc_y
    vfmadd231ps \accf_y, ymm27, \acc_y
    add \yptr, 292
.endm

.macro IQ2XS_STORE_TOK idx, accf_y, accf_x
    vextractf32x4 xmm26, \accf_y, 1
    vaddps xmm26, xmm26, \accf_x
    vmovhlps xmm28, xmm26, xmm26
    vaddps xmm26, xmm26, xmm28
    vmovshdup xmm28, xmm26
    vaddss xmm26, xmm26, xmm28
    vmulss xmm26, xmm26, xmm29
    mov rax, [rcx + 8*\idx]
    vmovss dword ptr [rax + rdx*4], xmm26
.endm

.section .rdata, "dr"
.p2align 6
.Lmt_shift0369:
    .quad 0, 3, 6, 9
.Lmt_step_idx32_0:
    .short 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4
    .short 8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12
.Lmt_iq2xs_idx0:
    .short 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
    .short 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
.Lmt_mask7_16:
    .short 7
.Lmt_mask15_16:
    .short 15
.Lmt_one16:
    .short 1
.Lmt_four16:
    .short 4
.Lmt_one8:
    .byte 1
.Lmt_eighth:
    .long 0x3e000000

.section .text

.macro DEF_IQ1M_NT name, nt
.globl \name
.p2align 5
\name:
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 248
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

    mov [rsp + 160], rcx
    mov [rsp + 168], rdx
    mov dword ptr [rsp + 176], r8d
    mov [rsp + 192], r9
    mov rax, [rsp + 352]
    mov [rsp + 200], rax
    mov eax, dword ptr [rsp + 360]
    mov dword ptr [rsp + 180], eax
    mov r14, [rsp + 368]
    mov eax, dword ptr [rsp + 376]
    mov dword ptr [rsp + 208], eax
    mov qword ptr [rsp + 184], 0

    test r8d, r8d
    jle .Ldone_\name
    cmp dword ptr [rsp + 180], 0
    jle .Ldone_\name

    // Constant EVEX lane masks for depth-2 masked vbroadcastsd
    mov eax, 0x02
    kmovd k3, eax
    mov eax, 0x08
    kmovd k4, eax
    mov eax, 0x0C
    kmovd k5, eax

    vpxord zmm16, zmm16, zmm16
    vmovdqu64 ymm17, ymmword ptr [rip + .Lmt_shift0369]
    vpbroadcastw ymm18, word ptr [rip + .Lmt_mask7_16]
    vpbroadcastw zmm19, word ptr [rip + .Lmt_one16]
    vpbroadcastb zmm20, byte ptr [rip + .Lmt_one8]

    vmovdqu64 zmm22, zmmword ptr [rip + .Lmt_step_idx32_0]
    vpaddw zmm23, zmm22, zmm19
    vpaddw zmm24, zmm23, zmm19
    vpaddw zmm25, zmm24, zmm19

    mov r10, 0x00ff00ff00ff00ff
    mov r11, 0x0f000f000f000f00
    mov r15, 0xF000F000F000F000

.p2align 4
.Lrow_\name:
    mov rbx, [rsp + 160]
    mov r8d, dword ptr [rsp + 176]
    mov rax, [rsp + 192]
    mov rdi, [rax + 0]
    mov rsi, [rax + 8]
.if \nt >= 3
    mov r12, [rax + 16]
.endif
.if \nt >= 4
    mov r13, [rax + 24]
.endif

    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
.if \nt >= 3
    vxorps ymm2, ymm2, ymm2
    vxorps ymm6, ymm6, ymm6
.endif
.if \nt >= 4
    vxorps ymm3, ymm3, ymm3
    vxorps ymm7, ymm7, ymm7
.endif

.p2align 4
.Lblk_\name:
    prefetcht0 [rbx + 2048]
    prefetcht0 [rbx + 2112]

    vpbroadcastq ymm21, qword ptr [rbx + 48]
    vpsrlvq ymm21, ymm21, ymm17
    vpandd ymm21, ymm21, ymm18
    vpaddw ymm21, ymm21, ymm21
    vpaddw ymm21, ymm21, ymm19

    vpxord zmm8,  zmm8,  zmm8
    vpxord zmm9,  zmm9,  zmm9
    vpxord zmm12, zmm12, zmm12
    vpxord zmm13, zmm13, zmm13
.if \nt >= 3
    vpxord zmm10, zmm10, zmm10
    vpxord zmm14, zmm14, zmm14
.endif
.if \nt >= 4
    vpxord zmm11, zmm11, zmm11
    vpxord zmm15, zmm15, zmm15
.endif

    IQ1M_MT_CHUNK \nt, 0,  32, 4,   zmm22
    IQ1M_MT_CHUNK \nt, 8,  36, 68,  zmm23
    IQ1M_MT_CHUNK \nt, 16, 40, 132, zmm24
    IQ1M_MT_CHUNK \nt, 24, 44, 196, zmm25

    mov rax, qword ptr [rbx + 48]
    pext rax, rax, r15
    vmovd xmm26, eax
    vcvtph2ps xmm26, xmm26

    IQ1M_FOLD_TOK rdi, zmm8,  ymm8,  zmm12, ymm12, ymm0, ymm4
    IQ1M_FOLD_TOK rsi, zmm9,  ymm9,  zmm13, ymm13, ymm1, ymm5
.if \nt >= 3
    IQ1M_FOLD_TOK r12, zmm10, ymm10, zmm14, ymm14, ymm2, ymm6
.endif
.if \nt >= 4
    IQ1M_FOLD_TOK r13, zmm11, ymm11, zmm15, ymm15, ymm3, ymm7
.endif

    add rbx, 56
    dec r8d
    jnz .Lblk_\name

    mov rcx, [rsp + 200]
    mov rdx, [rsp + 184]
    mov r9d, dword ptr [rsp + 208]
    vmovss xmm29, dword ptr [rip + .Lmt_eighth]

    IQ1M_STORE_TOK 0, ymm0, xmm0, ymm4, xmm4, .Lst_\name
    IQ1M_STORE_TOK 1, ymm1, xmm1, ymm5, xmm5, .Lst_\name
.if \nt >= 3
    IQ1M_STORE_TOK 2, ymm2, xmm2, ymm6, xmm6, .Lst_\name
.endif
.if \nt >= 4
    IQ1M_STORE_TOK 3, ymm3, xmm3, ymm7, xmm7, .Lst_\name
.endif

    mov rax, [rsp + 160]
    add rax, [rsp + 168]
    mov [rsp + 160], rax
    inc qword ptr [rsp + 184]
    dec dword ptr [rsp + 180]
    jnz .Lrow_\name

.Ldone_\name:
    vzeroupper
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
    add rsp, 248
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    ret
.endm

.macro DEF_IQ2XS_NT name, nt
.globl \name
.p2align 5
\name:
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 248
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

    mov [rsp + 160], rcx
    mov [rsp + 168], rdx
    mov dword ptr [rsp + 176], r8d
    mov [rsp + 192], r9
    mov rax, [rsp + 352]
    mov [rsp + 200], rax
    mov eax, dword ptr [rsp + 360]
    mov dword ptr [rsp + 180], eax
    mov r14, [rsp + 368]
    mov qword ptr [rsp + 184], 0

    test r8d, r8d
    jle .Ldone_\name
    cmp dword ptr [rsp + 180], 0
    jle .Ldone_\name

    mov eax, 0x02
    kmovd k3, eax
    mov eax, 0x08
    kmovd k4, eax
    mov eax, 0x0C
    kmovd k5, eax

    vpxord zmm16, zmm16, zmm16
    vpbroadcastw xmm17, word ptr [rip + .Lmt_mask15_16]
    vpbroadcastw ymm18, word ptr [rip + .Lmt_one16]
    vpbroadcastw zmm19, word ptr [rip + .Lmt_four16]

    vmovdqu64 zmm22, zmmword ptr [rip + .Lmt_iq2xs_idx0]
    vpaddw zmm23, zmm22, zmm19
    vpaddw zmm24, zmm23, zmm19
    vpaddw zmm25, zmm24, zmm19

.p2align 4
.Lrow_\name:
    mov rbx, [rsp + 160]
    mov r8d, dword ptr [rsp + 176]
    mov rax, [rsp + 192]
    mov rdi, [rax + 0]
    mov rsi, [rax + 8]
.if \nt >= 3
    mov r12, [rax + 16]
.endif
.if \nt >= 4
    mov r13, [rax + 24]
.endif

    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
.if \nt >= 3
    vxorps ymm2, ymm2, ymm2
.endif
.if \nt >= 4
    vxorps ymm3, ymm3, ymm3
.endif

.p2align 4
.Lblk_\name:
    prefetcht0 [rbx + 2048]
    prefetcht0 [rbx + 2112]

    // Decode 16 4-bit scales (2s+1) -> ymm21 (all EVEX-clean!)
    vpmovzxbw xmm27, qword ptr [rbx + 66]
    vpandd xmm28, xmm27, xmm17
    vpsrlw xmm27, xmm27, 4
    vpunpcklwd xmm29, xmm28, xmm27
    vpunpckhwd xmm30, xmm28, xmm27
    vinserti32x4 ymm21, ymm29, xmm30, 1
    vpaddw ymm21, ymm21, ymm21
    vpaddw ymm21, ymm21, ymm18

    vpxord zmm8, zmm8, zmm8
    vpxord zmm9, zmm9, zmm9
.if \nt >= 3
    vpxord zmm10, zmm10, zmm10
.endif
.if \nt >= 4
    vpxord zmm11, zmm11, zmm11
.endif

    IQ2XS_MT_CHUNK \nt, 2,  4,   zmm22
    IQ2XS_MT_CHUNK \nt, 18, 68,  zmm23
    IQ2XS_MT_CHUNK \nt, 34, 132, zmm24
    IQ2XS_MT_CHUNK \nt, 50, 196, zmm25

    movzx eax, word ptr [rbx]
    vmovd xmm26, eax
    vcvtph2ps xmm26, xmm26

    IQ2XS_FOLD_TOK rdi, zmm8,  ymm8,  ymm0
    IQ2XS_FOLD_TOK rsi, zmm9,  ymm9,  ymm1
.if \nt >= 3
    IQ2XS_FOLD_TOK r12, zmm10, ymm10, ymm2
.endif
.if \nt >= 4
    IQ2XS_FOLD_TOK r13, zmm11, ymm11, ymm3
.endif

    add rbx, 74
    dec r8d
    jnz .Lblk_\name

    mov rcx, [rsp + 200]
    mov rdx, [rsp + 184]
    vmovss xmm29, dword ptr [rip + .Lmt_eighth]

    IQ2XS_STORE_TOK 0, ymm0, xmm0
    IQ2XS_STORE_TOK 1, ymm1, xmm1
.if \nt >= 3
    IQ2XS_STORE_TOK 2, ymm2, xmm2
.endif
.if \nt >= 4
    IQ2XS_STORE_TOK 3, ymm3, xmm3
.endif

    mov rax, [rsp + 160]
    add rax, [rsp + 168]
    mov [rsp + 160], rax
    inc qword ptr [rsp + 184]
    dec dword ptr [rsp + 180]
    jnz .Lrow_\name

.Ldone_\name:
    vzeroupper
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
    add rsp, 248
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    ret
.endm

DEF_IQ1M_NT ds4_iq1m_nt2_zen5_asm, 2
DEF_IQ1M_NT ds4_iq1m_nt3_zen5_asm, 3
DEF_IQ1M_NT ds4_iq1m_nt4_zen5_asm, 4

DEF_IQ2XS_NT ds4_iq2xs_nt2_zen5_asm, 2
DEF_IQ2XS_NT ds4_iq2xs_nt3_zen5_asm, 3
DEF_IQ2XS_NT ds4_iq2xs_nt4_zen5_asm, 4
