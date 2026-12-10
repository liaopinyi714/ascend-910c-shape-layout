/*
 * bmm_chain.cpp —— 真实调用链（BMM + Softmax 下游）的布局选择，v2：
 *   - 三条路径各自独立的 C（BMM 输出）与 D（Softmax 输出）缓冲区，逐路径立即读回校验；
 *   - 输入改为非均匀（避免理想点积舍入后全相同）；
 *   - 单独记录 setup 的一次性 Cast 时间；
 *   - 输出逐 iter 设备/主机计时（CSV 可直接落盘）。
 *
 * P1 原路径      : 每 iter aclnnBatchMatMul(A, B_view)（内部 Slice）-> Softmax
 * P2 每次显式物化: 每 iter aclnnCast(B_view -> B_cont) -> BMM -> Softmax
 * P3 提前转换复用: setup 一次 Cast(B_view -> B_cont)；之后每 iter 只 BMM -> Softmax
 *
 * 用法: ./bmm_chain <N> <N_stride> [iters]
 */
#include <acl/acl.h>
#include "aclnnop/aclnn_batch_matmul.h"
#include "aclnnop/aclnn_cast.h"
#include "aclnnop/aclnn_softmax.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(call)                                                                   \
    do {                                                                           \
        aclError _e = (call);                                                      \
        if (_e != ACL_SUCCESS) {                                                   \
            fprintf(stderr, "[FATAL] %s:%d %s -> %d\n", __FILE__, __LINE__, #call, \
                    (int)_e);                                                      \
            return 2;                                                              \
        }                                                                          \
    } while (0)
#define CKX(call)                                                                  \
    do {                                                                           \
        aclError _e = (call);                                                      \
        if (_e != ACL_SUCCESS) {                                                   \
            fprintf(stderr, "[FATAL] %s:%d %s -> %d\n", __FILE__, __LINE__, #call, \
                    (int)_e);                                                      \
            exit(2);                                                               \
        }                                                                          \
    } while (0)
#define ACK(call)                                                                  \
    do {                                                                           \
        aclnnStatus _s = (call);                                                   \
        if (_s != 0) {                                                             \
            fprintf(stderr, "[FATAL] %s:%d %s -> %d\n", __FILE__, __LINE__, #call, \
                    (int)_s);                                                      \
            return 3;                                                              \
        }                                                                          \
    } while (0)
#define ACKX(call)                                                                 \
    do {                                                                           \
        aclnnStatus _s = (call);                                                   \
        if (_s != 0) {                                                             \
            fprintf(stderr, "[FATAL] %s:%d %s -> %d\n", __FILE__, __LINE__, #call, \
                    (int)_s);                                                      \
            exit(3);                                                               \
        }                                                                          \
    } while (0)

static const int BA = 16, M = 512, K = 4096;
static const size_t ALIGN2M = (size_t)2 << 20;

static void *dev_malloc_aligned(size_t sz, void **raw)
{
    aclError r = aclrtMalloc(raw, sz + ALIGN2M, ACL_MEM_MALLOC_HUGE_FIRST);
    if (r != ACL_SUCCESS) {
        fprintf(stderr, "[FATAL] aclrtMalloc(%zu) -> %d\n", sz, (int)r);
        exit(2);
    }
    uintptr_t p = (uintptr_t)*raw;
    return (void *)((p + ALIGN2M - 1) & ~(uintptr_t)(ALIGN2M - 1));
}

static aclTensor *mk3(int64_t d0, int64_t d1, int64_t d2, void *p, int64_t storage_d2 = -1)
{
    int64_t shape[3] = {d0, d1, d2};
    int64_t s2 = (storage_d2 > 0) ? storage_d2 : d2;
    int64_t stride[3] = {d1 * s2, s2, 1};
    int64_t storage[3] = {d0, d1, s2};
    return aclCreateTensor(shape, 3, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, storage, 3, p);
}

static double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv)
{
    const int64_t N = (argc >= 2) ? atoll(argv[1]) : 4032;
    const int64_t N_stride = (argc >= 3) ? atoll(argv[2]) : 4096;
    const int iters = (argc >= 4) ? atoi(argv[3]) : 5;

    CK(aclInit(nullptr));
    ACK(aclnnInit(nullptr));
    CK(aclrtSetDevice(0));
    aclrtStream st = nullptr;
    CK(aclrtCreateStream(&st));

    const size_t asz = (size_t)BA * M * K * 2;
    const size_t bview_sz = (size_t)BA * K * N_stride * 2;
    const size_t bcont_sz = (size_t)BA * K * N * 2;
    const size_t csz = (size_t)BA * M * N * 2;

    void *ra = nullptr, *rbv = nullptr, *rbc = nullptr, *rz = nullptr;
    void *ra_c1 = nullptr, *ra_c2 = nullptr, *ra_c3 = nullptr;
    void *ra_d1 = nullptr, *ra_d2 = nullptr, *ra_d3 = nullptr;
    void *da = dev_malloc_aligned(asz, &ra);
    void *dbv = dev_malloc_aligned(bview_sz, &rbv);
    void *dbc = dev_malloc_aligned(bcont_sz, &rbc);
    void *dc1 = dev_malloc_aligned(csz, &ra_c1);
    void *dc2 = dev_malloc_aligned(csz, &ra_c2);
    void *dc3 = dev_malloc_aligned(csz, &ra_c3);
    void *dd1 = dev_malloc_aligned(csz, &ra_d1);
    void *dd2 = dev_malloc_aligned(csz, &ra_d2);
    void *dd3 = dev_malloc_aligned(csz, &ra_d3);

    /* 有界、带符号、非均匀 FP16：幅值 0x2C00~0x37FF（约 0.0625~0.496），随机符号。
     * 点积上界 4096*0.5*0.5=1024，远低于 FP16 有限上限 65504。 */
    auto gen_half = [](size_t i, uint32_t seed) -> uint16_t {
        uint16_t mag = (uint16_t)(0x2C00 + ((i * 7919u + seed) % 3072u));
        return (uint16_t)(mag | (((i / 3 + seed) % 2) ? 0x8000 : 0));
    };
    std::vector<uint16_t> za(asz / 2), zb(bview_sz / 2);
    for (size_t i = 0; i < za.size(); ++i) za[i] = gen_half(i, 11);
    for (size_t i = 0; i < zb.size(); ++i) zb[i] = gen_half(i, 104729);
    CK(aclrtMemcpy(da, asz, za.data(), asz, ACL_MEMCPY_HOST_TO_DEVICE));
    CK(aclrtMemcpy(dbv, bview_sz, zb.data(), bview_sz, ACL_MEMCPY_HOST_TO_DEVICE));

    void *wsp = nullptr;
    CK(aclrtMalloc(&wsp, 1024u << 20, ACL_MEM_MALLOC_HUGE_FIRST));

    aclTensor *A = mk3(BA, M, K, da);
    aclTensor *B_view = mk3(BA, K, N, dbv, N_stride);
    aclTensor *B_cont = mk3(BA, K, N, dbc);
    aclTensor *C1 = mk3(BA, M, N, dc1);
    aclTensor *C2 = mk3(BA, M, N, dc2);
    aclTensor *C3 = mk3(BA, M, N, dc3);
    aclTensor *D1 = mk3(BA, M, N, dd1);
    aclTensor *D2 = mk3(BA, M, N, dd2);
    aclTensor *D3 = mk3(BA, M, N, dd3);

    auto run_cast = [&]() {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        ACKX(aclnnCastGetWorkspaceSize(B_view, ACL_FLOAT16, B_cont, &ws, &ex));
        ACKX(aclnnCast(wsp, ws, ex, st));
    };
    auto run_bmm = [&](aclTensor *B, aclTensor *C) {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        ACKX(aclnnBatchMatMulGetWorkspaceSize(A, B, C, 0, &ws, &ex));
        ACKX(aclnnBatchMatMul(wsp, ws, ex, st));
    };
    auto run_softmax = [&](aclTensor *C, aclTensor *D) {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        ACKX(aclnnSoftmaxGetWorkspaceSize(C, -1, D, &ws, &ex));
        ACKX(aclnnSoftmax(wsp, ws, ex, st));
    };

    /* setup：先预热 Cast（含首次编译），再计时一次稳态 Cast */
    run_cast();
    CK(aclrtSynchronizeStream(st));
    aclrtEvent e0 = nullptr, e1 = nullptr;
    CK(aclrtCreateEvent(&e0));
    CK(aclrtCreateEvent(&e1));
    CK(aclrtRecordEvent(e0, st));
    run_cast();
    CK(aclrtRecordEvent(e1, st));
    CK(aclrtSynchronizeStream(st));
    float once_cast_ms = 0.0f;
    CK(aclrtEventElapsedTime(&once_cast_ms, e0, e1));
    CK(aclrtDestroyEvent(e0));
    CK(aclrtDestroyEvent(e1));

    auto launch_p1 = [&]() { run_bmm(B_view, C1); run_softmax(C1, D1); };
    auto launch_p2 = [&]() { run_cast(); run_bmm(B_cont, C2); run_softmax(C2, D2); };
    auto launch_p3 = [&]() { run_bmm(B_cont, C3); run_softmax(C3, D3); };

    struct Res { std::vector<double> dev, host; };
    auto bench = [&](auto fn) -> Res {
        Res r;
        for (int it = 0; it < iters; ++it) {
            aclrtEvent x0 = nullptr, x1 = nullptr;
            CKX(aclrtCreateEvent(&x0));
            CKX(aclrtCreateEvent(&x1));
            auto t0 = std::chrono::steady_clock::now();
            CKX(aclrtRecordEvent(x0, st));
            fn();
            CKX(aclrtRecordEvent(x1, st));
            CKX(aclrtSynchronizeStream(st));
            auto t1 = std::chrono::steady_clock::now();
            float ms = 0.0f;
            CKX(aclrtEventElapsedTime(&ms, x0, x1));
            r.dev.push_back(ms);
            r.host.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            aclrtDestroyEvent(x0);
            aclrtDestroyEvent(x1);
        }
        return r;
    };

    /* 预热 */
    launch_p1(); CK(aclrtSynchronizeStream(st));
    launch_p2(); CK(aclrtSynchronizeStream(st));
    launch_p3(); CK(aclrtSynchronizeStream(st));

    Res p1 = bench(launch_p1);
    auto readback = [&](void *p) {
        std::vector<uint16_t> h(csz / 2);
        CKX(aclrtMemcpy(h.data(), csz, p, csz, ACL_MEMCPY_DEVICE_TO_HOST));
        return h;
    };
    auto c1 = readback(dc1), d1 = readback(dd1);

    Res p2 = bench(launch_p2);
    auto c2 = readback(dc2), d2 = readback(dd2);
    Res p3 = bench(launch_p3);
    auto c3 = readback(dc3), d3 = readback(dd3);

    auto h2f = [](uint16_t h) -> float {
        uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
        float v;
        if (e == 0) v = m ? std::ldexp((float)m / 1024.0f, -14) : 0.0f;
        else if (e == 31) v = m ? NAN : INFINITY;
        else v = std::ldexp(1.0f + (float)m / 1024.0f, (int)e - 15);
        return s ? -v : v;
    };
    auto nonfinite = [&](const std::vector<uint16_t> &x) {
        size_t n = 0;
        for (auto h : x) if (!std::isfinite(h2f(h))) ++n;
        return n;
    };
    auto diff = [&](const std::vector<uint16_t> &x, const std::vector<uint16_t> &y) {
        double mx = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            double d = std::fabs((double)h2f(x[i]) - (double)h2f(y[i]));
            if (d > mx) mx = d;
        }
        return mx;
    };

    const double extra_mb = (double)bcont_sz / (1024.0 * 1024.0);
    printf("N=%lld N_stride=%lld iters=%d\n", (long long)N, (long long)N_stride, iters);
    printf("once_cast_ms=%.3f\n", once_cast_ms);
    printf("--- per-iter (path,iter,dev_ms,host_ms) ---\n");
    for (int i = 0; i < iters; ++i) printf("P1,%d,%.4f,%.4f\n", i, p1.dev[i], p1.host[i]);
    for (int i = 0; i < iters; ++i) printf("P2,%d,%.4f,%.4f\n", i, p2.dev[i], p2.host[i]);
    for (int i = 0; i < iters; ++i) printf("P3,%d,%.4f,%.4f\n", i, p3.dev[i], p3.host[i]);
    printf("--- summary ---\n");
    printf("P1 dev=%.3f host=%.3f conv_per_iter=1(internal Slice) mem=0\n",
           median(p1.dev), median(p1.host));
    printf("P2 dev=%.3f host=%.3f conv_per_iter=1(explicit Cast) mem=%.1fMB\n",
           median(p2.dev), median(p2.host), extra_mb);
    printf("P3 dev=%.3f host=%.3f conv_total=1(setup) mem=%.1fMB\n",
           median(p3.dev), median(p3.host), extra_mb);
    printf("saving_vs_P1: P2=%.1f%% P3=%.1f%% (dev)\n",
           100.0 * (median(p1.dev) - median(p2.dev)) / median(p1.dev),
           100.0 * (median(p1.dev) - median(p3.dev)) / median(p1.dev));
    printf("nonfinite: C1=%zu C2=%zu C3=%zu D1=%zu D2=%zu D3=%zu\n",
           nonfinite(c1), nonfinite(c2), nonfinite(c3),
           nonfinite(d1), nonfinite(d2), nonfinite(d3));
    printf("max_abs: C1-C2=%.6f C1-C3=%.6f D1-D2=%.6f D1-D3=%.6f\n",
           diff(c1, c2), diff(c1, c3), diff(d1, d2), diff(d1, d3));

    CK(aclrtFree(wsp));
    CK(aclrtFree(ra)); CK(aclrtFree(rbv)); CK(aclrtFree(rbc));
    for (void *p : {ra_c1, ra_c2, ra_c3, ra_d1, ra_d2, ra_d3}) CK(aclrtFree(p));
    for (aclTensor *t : {A, B_view, B_cont, C1, C2, C3, D1, D2, D3}) aclDestroyTensor(t);
    CK(aclrtDestroyStream(st));
    aclrtResetDevice(0);
    aclnnFinalize();
    aclFinalize();
    return 0;
}