// include/maya/platform/dedicated.hpp - an APU's dedicated GPU memory on Windows, as DXGI reports it.
//
// On Windows, HIP's total memory for an integrated GPU is its carve-out (the memory the BIOS dedicates to it) plus
// shared system memory: a Radeon 8065S with 160 GB of its own reports ~172.  What the engines put in the shared part
// pages under Windows - GLM's 8K-token prompts ran at 62 instead of 159 tok/s (#206), DeepSeek's Maya-S decoded at
// 2.45 tok/s on a 160 GB Strix Halo (v1.1.19) - so both keep their expert pools within the dedicated memory
// (glm_fast_path.cu pool_check, ds4_model.cu mem_info).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi.h>
#include <pdh.h>
#include <cstdlib>
#include <cwchar>
#include <mutex>
#include <vector>
#endif

namespace maya::platform {

/// The dedicated video memory DXGI reports for the adapter with this LUID (8 bytes: a device property's luid), or -
/// no adapter with it - the one AMD adapter's; 0 when unknown, and off Windows.  dxgi.dll is loaded here, so no
/// program links it for this.
inline uint64_t dedicated_bytes(const void* luid) {
#if defined(_WIN32)
    HMODULE m = LoadLibraryA("dxgi.dll");
    if (m == nullptr) return 0;
    using Create = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(m, "CreateDXGIFactory1")));
    static const GUID kFactory1 = {0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
    IDXGIFactory1* f = nullptr;
    uint64_t ded = 0, amd = 0;
    int n_amd = 0;
    if (create != nullptr && SUCCEEDED(create(kFactory1, (void**) &f)) && f != nullptr) {
        IDXGIAdapter1* a = nullptr;
        for (UINT i = 0; f->EnumAdapters1(i, &a) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(a->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                if (luid != nullptr && std::memcmp(&d.AdapterLuid, luid, sizeof(d.AdapterLuid)) == 0)
                    ded = d.DedicatedVideoMemory;
                if (d.VendorId == 0x1002) {
                    amd = d.DedicatedVideoMemory;
                    ++n_amd;
                }
            }
            a->Release();
        }
        f->Release();
    }
    FreeLibrary(m);
    return ded > 0 ? ded : n_amd == 1 ? amd : 0;   // (no LUID match: the one AMD adapter)
#else
    (void) luid;
    return 0;
#endif
}

/// What OTHER programs hold of this adapter's dedicated memory right now: Windows' "GPU Adapter Memory" counter for
/// the adapter (every process) less this process's own "GPU Process Memory" one, both of one collection.  False when
/// the counters cannot be read (no pdh.dll, no such counters, the adapter not listed) - and off Windows.
///
/// Why: HIP's hipMemGetInfo on Windows counts only this process's allocations - a card with 4.4 GB held by other
/// programs (a VM's display, a browser, the desktop) still reads "20 of 20 GB free", the engine plans its experts
/// into all of it, and Windows then keeps the overflow in shared system memory: an RX 7900 XT with a QEMU guest
/// holding 3.5 GB of it ran DeepSeek-V4.1-Flash with 6.2 GB of the card's allocations in shared memory (2.3 tok/s
/// that night, its shards on a slow disk as well: the two causes were not measured apart).  DXGI's own per-process
/// budget (QueryVideoMemoryInfo) does not help: it stayed at 19.1 of 20.4 GB with another process holding 17.7 GB of
/// the card.  pdh.dll is loaded here, so no program links it.
inline bool others_dedicated_bytes(const void* luid, uint64_t* others) {
#if defined(_WIN32)
    if (luid == nullptr || others == nullptr) return false;
    LUID id{};
    std::memcpy(&id, luid, sizeof id);
    using OpenQ = PDH_STATUS(WINAPI*)(LPCWSTR, DWORD_PTR, PDH_HQUERY*);
    using AddC = PDH_STATUS(WINAPI*)(PDH_HQUERY, LPCWSTR, DWORD_PTR, PDH_HCOUNTER*);
    using Collect = PDH_STATUS(WINAPI*)(PDH_HQUERY);
    using GetArr = PDH_STATUS(WINAPI*)(PDH_HCOUNTER, DWORD, LPDWORD, LPDWORD, PPDH_FMT_COUNTERVALUE_ITEM_W);
    using CloseQ = PDH_STATUS(WINAPI*)(PDH_HQUERY);
    struct Pdh {
        HMODULE m = nullptr;
        OpenQ open = nullptr;
        AddC add = nullptr;
        Collect collect = nullptr;
        GetArr arr = nullptr;
        CloseQ close = nullptr;
        PDH_HQUERY q = nullptr;
        PDH_HCOUNTER ca = nullptr, cp = nullptr;
        std::mutex mu;
        bool load() {
            if (m != nullptr) return arr != nullptr;
            m = LoadLibraryA("pdh.dll");
            if (m == nullptr) return false;
            auto sym = [&](const char* n) { return reinterpret_cast<void*>(GetProcAddress(m, n)); };
            open = reinterpret_cast<OpenQ>(sym("PdhOpenQueryW"));
            add = reinterpret_cast<AddC>(sym("PdhAddEnglishCounterW"));
            collect = reinterpret_cast<Collect>(sym("PdhCollectQueryData"));
            close = reinterpret_cast<CloseQ>(sym("PdhCloseQuery"));
            const auto a = reinterpret_cast<GetArr>(sym("PdhGetFormattedCounterArrayW"));
            if (open == nullptr || add == nullptr || collect == nullptr || close == nullptr) return false;
            arr = a;
            return arr != nullptr;
        }
        void shut() {
            if (q != nullptr) close(q);
            q = nullptr;
            ca = cp = nullptr;
        }
        bool ready() {
            if (q != nullptr) return true;
            if (open(nullptr, 0, &q) != ERROR_SUCCESS) {
                q = nullptr;
                return false;
            }
            if (add(q, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &ca) != ERROR_SUCCESS ||
                add(q, L"\\GPU Process Memory(*)\\Dedicated Usage", 0, &cp) != ERROR_SUCCESS) {
                shut();
                return false;
            }
            return true;
        }
        // the counter's instance `name`: its value, -1 when it is not listed
        long long value(PDH_HCOUNTER c, const wchar_t* name) {
            DWORD sz = 0, n = 0;
            (void) arr(c, PDH_FMT_LARGE, &sz, &n, nullptr);
            if (sz == 0) return -1;
            std::vector<unsigned char> buf(sz);
            auto* it = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buf.data());
            if (arr(c, PDH_FMT_LARGE, &sz, &n, it) != ERROR_SUCCESS) return -1;
            long long v = -1;
            for (DWORD i = 0; i < n; ++i)
                if (it[i].szName != nullptr && _wcsicmp(it[i].szName, name) == 0)
                    v = (v < 0 ? 0 : v) + it[i].FmtValue.largeValue;
            return v;
        }
        // the per-process counter summed over the OTHER processes on the adapter `tail` (instances
        // "pid_<n>_<tail>" but `own`)
        long long others_sum(PDH_HCOUNTER c, const wchar_t* tail, const wchar_t* own) {
            DWORD sz = 0, n = 0;
            (void) arr(c, PDH_FMT_LARGE, &sz, &n, nullptr);
            if (sz == 0) return 0;
            std::vector<unsigned char> buf(sz);
            auto* it = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buf.data());
            if (arr(c, PDH_FMT_LARGE, &sz, &n, it) != ERROR_SUCCESS) return 0;
            const size_t tl = wcslen(tail);
            long long v = 0;
            for (DWORD i = 0; i < n; ++i) {
                const wchar_t* s = it[i].szName;
                if (s == nullptr || _wcsnicmp(s, L"pid_", 4) != 0 || _wcsicmp(s, own) == 0) continue;
                const size_t l = wcslen(s);
                if (l > tl && _wcsicmp(s + l - tl, tail) == 0 && s[l - tl - 1] == L'_' && it[i].FmtValue.largeValue > 0)
                    v += it[i].FmtValue.largeValue;
            }
            return v;
        }
    };
    static Pdh pdh;
    std::lock_guard<std::mutex> lk(pdh.mu);
    if (!pdh.load()) return false;
    wchar_t adapter[64], proc[96];
    swprintf(adapter, 64, L"luid_0x%08X_0x%08X_phys_0", (unsigned) id.HighPart, (unsigned) id.LowPart);
    swprintf(proc, 96, L"pid_%lu_luid_0x%08X_0x%08X_phys_0", (unsigned long) GetCurrentProcessId(),
             (unsigned) id.HighPart, (unsigned) id.LowPart);
    // (a query kept open lists the instances it had when it was made: this process's own appears with its first
    //  allocation, so a miss of it makes the query anew - once)
    for (int pass = 0; pass < 2; ++pass) {
        if (!pdh.ready() || pdh.collect(pdh.q) != ERROR_SUCCESS) {
            pdh.shut();
            return false;
        }
        const long long all = pdh.value(pdh.ca, adapter);
        if (all < 0) {
            pdh.shut();
            return false;
        }
        const long long own = pdh.value(pdh.cp, proc);
        if (own < 0 && pass == 0) {
            pdh.shut();
            continue;
        }
        const long long mine = own < 0 ? 0 : own;
        *others = all > mine ? (uint64_t) (all - mine) : 0;
        // (#ds4-r6) and what the other processes have COMMITTED there, resident or not: the adapter's counter counts
        // only what sits in VRAM now, and a desktop paged out by the last big start (dwm: 1.83 GB committed, 0.4 of
        // it resident) pages back in as it draws - over the engine's buffers: an RX 7900 XT ran a one-row step in
        // 170-210 ms in place of 77 until 2 GiB more stayed free.  The larger of the two.  MAYA_VRAM_OTHERS_COMMITTED=0:
        // the adapter's counter alone
        static const bool committed = [] {
            const char* v = std::getenv("MAYA_VRAM_OTHERS_COMMITTED");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (committed) {
            const long long c = pdh.others_sum(pdh.cp, adapter, proc);
            if (c > 0 && (uint64_t) c > *others) *others = (uint64_t) c;
        }
        return true;
    }
    return false;
#else
    (void) luid;
    (void) others;
    return false;
#endif
}

}  // namespace maya::platform
