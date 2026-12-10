/*
 * bmm_pad_fair.cpp —— 三种补边路径公平对比（独立输出 + 分段计时 + 逐次记录）。
 *
 * 路径（各自独立输出缓冲区，最后分别校验）：
 *   A 原始      : B[BA,K,N_bad] -> BMM -> C_a[BA,M,N_bad]
 *   B 运行时 Pad: Pad(B -> B_pad[BA,K,N_good], 0) -> BMM -> C_b[BA,M,N_good]
 *   C 预对齐    : B_pre[BA,K,N_good]（setup 构造一次） -> BMM -> C_c[BA,M,N_good]
 *
 * 计时：每 iter 只在末尾 sync 一次；设备用 aclrtEvent；主机用 chrono。
 *       GetWorkspaceSize 单独重复 10 次取均值（get_ms），用于判断 host 侧是否由它主导。
 * 正确性：非恒定输入；A 的 C_a 分别与 B 的 C_b、C 的 C_c 的前 N_bad 列比较。
 * 输出：每路径每 iter 的 dev/host + get_ms（CSV 可直接落盘，见 stdout）。
 *
 * 用法: ./bmm_pad_fair <N_bad> <N_good> [iters]
 */
#include <acl/acl.h>
#include "aclnnop/aclnn_batch_matmul.h"
#include "aclnnop/aclnn_constant_pad_nd.h"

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

static aclTensor *mk3(int64_t d0, int64_t d1, int64_t d2, void *p)
{
    int64_t shape[3] = {d0, d1, d2};
    int64_t stride[3] = {d1 * d2, d2, 1};
    return aclCreateTensor(shape, 3, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shape, 3, p);
}

static double ms_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv)
{
    const int64_t N_bad = (argc >= 2) ? atoll(argv[1]) : 4100;
    const int64_t N_good = (argc >= 3) ? atoll(argv[2]) : 4352;
    const int iters = (argc >= 4) ? atoi(argv[3]) : 5;
    if (N_good <= N_bad) return 1;

    CK(aclInit(nullptr));
    ACK(aclnnInit(nullptr));
    CK(aclrtSetDevice(0));
    aclrtStream st = nullptr;
    CK(aclrtCreateStream(&st));

    const size_t asz = (size_t)BA * M * K * 2;
    const size_t bsz = (size_t)BA * K * N_bad * 2;
    const size_t csz = (size_t)BA * M * N_bad * 2;
    const size_t bpad_sz = (size_t)BA * K * N_good * 2;
    const size_t cpad_sz = (size_t)BA * M * N_good * 2;

    void *ra = nullptr, *rb = nullptr, *rca = nullptr, *rcb = nullptr, *rcc = nullptr,
         *rbp = nullptr;
    void *da = dev_malloc_aligned(asz, &ra);
    void *db = dev_malloc_aligned(bsz, &rb);
    void *dc_a = dev_malloc_aligned(csz, &rca);
    void *dc_b = dev_malloc_aligned(cpad_sz, &rcb);
    void *dc_c = dev_malloc_aligned(cpad_sz, &rcc);
    void *dbp = dev_malloc_aligned(bpad_sz, &rbp);

    std::vector<uint16_t> za(asz / 2), zb(bsz / 2);
    for (size_t i = 0; i < za.size(); ++i) za[i] = (uint16_t)(0x2C00 + (i % 13));
    for (size_t i = 0; i < zb.size(); ++i) zb[i] = (uint16_t)(0x3000 + (i % 11));
    CK(aclrtMemcpy(da, asz, za.data(), asz, ACL_MEMCPY_HOST_TO_DEVICE));
    CK(aclrtMemcpy(db, bsz, zb.data(), bsz, ACL_MEMCPY_HOST_TO_DEVICE));

    aclTensor *A = mk3(BA, M, K, da);
    aclTensor *B = mk3(BA, K, N_bad, db);
    aclTensor *C_a = mk3(BA, M, N_bad, dc_a);
    aclTensor *Bp = mk3(BA, K, N_good, dbp);
    aclTensor *C_b = mk3(BA, M, N_good, dc_b);
    aclTensor *C_c = mk3(BA, M, N_good, dc_c);

    int64_t padv[2] = {0, N_good - N_bad};
    aclIntArray *pad = aclCreateIntArray(padv, 2);
    uint16_t zero_h = 0;
    aclScalar *zero = aclCreateScalar(&zero_h, ACL_FLOAT16);

    /* setup：预构造 B_pre */
    uint64_t ws_pad = 0;
    aclOpExecutor *ex_pad = nullptr;
    ACK(aclnnConstantPadNdGetWorkspaceSize(B, pad, zero, Bp, &ws_pad, &ex_pad));
    void *wsp_pad = nullptr;
    CK(aclrtMalloc(&wsp_pad, ws_pad > 0 ? (size_t)ws_pad : 1, ACL_MEM_MALLOC_HUGE_FIRST));
    ACK(aclnnConstantPadNd(wsp_pad, ws_pad, ex_pad, st));
    CK(aclrtSynchronizeStream(st));

    uint64_t ws0 = 0;
    aclOpExecutor *ex0 = nullptr;
    ACK(aclnnBatchMatMulGetWorkspaceSize(A, B, C_a, 0, &ws0, &ex0));
    void *wsp_a = nullptr;
    CK(aclrtMalloc(&wsp_a, ws0 ? (size_t)ws0 : 1, ACL_MEM_MALLOC_HUGE_FIRST));
    uint64_t ws1 = 0;
    ACK(aclnnBatchMatMulGetWorkspaceSize(A, Bp, C_b, 0, &ws1, &ex0));
    void *wsp_p = nullptr;
    CK(aclrtMalloc(&wsp_p, ws1 ? (size_t)ws1 : 1, ACL_MEM_MALLOC_HUGE_FIRST));

    auto get_orig = [&]() {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        ACKX(aclnnBatchMatMulGetWorkspaceSize(A, B, C_a, 0, &ws, &ex));
    };
    auto launch_orig = [&]() {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        ACKX(aclnnBatchMatMulGetWorkspaceSize(A, B, C_a, 0, &ws, &ex));
        ACKX(aclnnBatchMatMul(wsp_a, ws, ex, st));
    };
    auto launch_pad_then_bmm = [&]() {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        ACKX(aclnnConstantPadNdGetWorkspaceSize(B, pad, zero, Bp, &ws, &ex));
        ACKX(aclnnConstantPadNd(wsp_pad, ws, ex, st));
        ACKX(aclnnBatchMatMulGetWorkspaceSize(A, Bp, C_b, 0, &ws, &ex));
        ACKX(aclnnBatchMatMul(wsp_p, ws, ex, st));
    };
    auto get_pre = [&]() {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        ACKX(aclnnBatchMatMulGetWorkspaceSize(A, Bp, C_c, 0, &ws, &ex));
    };
    auto launch_pre = [&]() {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        ACKX(aclnnBatchMatMulGetWorkspaceSize(A, Bp, C_c, 0, &ws, &ex));
        ACKX(aclnnBatchMatMul(wsp_p, ws, ex, st));
    };
    /* B 路径的 Get 开销 = Pad Get + BMM Get；整体 host 计时已含，这里单独测 BMM Get 近似 */
    auto get_pad_path = [&]() {
        uint64_t ws = 0; aclOpExecutor *ex = nullptr;
        ACKX(aclnnConstantPadNdGetWorkspaceSize(B, pad, zero, Bp, &ws, &ex));
        ACKX(aclnnBatchMatMulGetWorkspaceSize(A, Bp, C_b, 0, &ws, &ex));
    };

    /* 预热 */
    launch_orig(); CK(aclrtSynchronizeStream(st));
    launch_pad_then_bmm(); CK(aclrtSynchronizeStream(st));
    launch_pre(); CK(aclrtSynchronizeStream(st));

    struct Res { std::vector<double> dev, host; };
    auto bench = [&](auto launch_fn) -> Res {
        Res r;
        for (int it = 0; it < iters; ++it) {
            aclrtEvent e0 = nullptr, e1 = nullptr;
            CKX(aclrtCreateEvent(&e0));
            CKX(aclrtCreateEvent(&e1));
            auto t0 = std::chrono::steady_clock::now();
            CKX(aclrtRecordEvent(e0, st));
            launch_fn();
            CKX(aclrtRecordEvent(e1, st));
            CKX(aclrtSynchronizeStream(st));
            auto t1 = std::chrono::steady_clock::now();
            float ms = 0.0f;
            CKX(aclrtEventElapsedTime(&ms, e0, e1));
            r.dev.push_back(ms);
            r.host.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            aclrtDestroyEvent(e0);
            aclrtDestroyEvent(e1);
        }
        return r;
    };
    auto measure_get = [&](auto get_fn) {
        std::vector<double> v;
        for (int i = 0; i < 10; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            get_fn();
            v.push_back(ms_since(t0));
        }
        return median(v);
    };

    double get_a = measure_get(get_orig);
    double get_b = measure_get(get_pad_path);
    double get_c = measure_get(get_pre);

    Res a = bench(launch_orig);
    Res b = bench(launch_pad_then_bmm);
    Res c = bench(launch_pre);

    /* 校验：A 的 C_a 分别与 B/C 的前 N_bad 列比较 */
    auto readback = [&](void *p, size_t sz) {
        std::vector<uint16_t> h(sz / 2);
        CKX(aclrtMemcpy(h.data(), sz, p, sz, ACL_MEMCPY_DEVICE_TO_HOST));
        return h;
    };
    auto hc_a = readback(dc_a, csz);
    auto hc_b = readback(dc_b, cpad_sz);
    auto hc_c = readback(dc_c, cpad_sz);
    auto h2f = [](uint16_t h) -> float {
        uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
        float v;
        if (e == 0) v = m ? std::ldexp((float)m / 1024.0f, -14) : 0.0f;
        else if (e == 31) v = m ? NAN : INFINITY;
        else v = std::ldexp(1.0f + (float)m / 1024.0f, (int)e - 15);
        return s ? -v : v;
    };
    auto diff = [&](const std::vector<uint16_t> &ref, const std::vector<uint16_t> &got,
                    int64_t stride_cols) {
        double mx = 0.0;
        for (int bb = 0; bb < BA; ++bb)
            for (int i = 0; i < M; ++i)
                for (int j = 0; j < N_bad; ++j) {
                    size_t ir = ((size_t)bb * M + i) * N_bad + j;
                    size_t ig = ((size_t)bb * M + i) * stride_cols + j;
                    double d = std::fabs((double)h2f(ref[ir]) - (double)h2f(got[ig]));
                    if (d > mx) mx = d;
                }
        return mx;
    };
    double max_b = diff(hc_a, hc_b, N_good);
    double max_c = diff(hc_a, hc_c, N_good);

    const double extra_mb = (double)(N_good - N_bad) * (K * BA + M * BA) * 2 / (1024.0 * 1024.0);
    printf("N_bad=%lld N_good=%lld iters=%d\n", (long long)N_bad, (long long)N_good, iters);
    printf("get_ms: A=%.4f B=%.4f C=%.4f\n", get_a, get_b, get_c);
    printf("--- per-iter (path,iter,dev_ms,host_ms) ---\n");
    for (int i = 0; i < iters; ++i)
        printf("A,%d,%.4f,%.4f\n", i, a.dev[i], a.host[i]);
    for (int i = 0; i < iters; ++i)
        printf("B,%d,%.4f,%.4f\n", i, b.dev[i], b.host[i]);
    for (int i = 0; i < iters; ++i)
        printf("C,%d,%.4f,%.4f\n", i, c.dev[i], c.host[i]);
    printf("--- summary ---\n");
    printf("A dev=%.3f host=%.3f\n", median(a.dev), median(a.host));
    printf("B dev=%.3f host=%.3f\n", median(b.dev), median(b.host));
    printf("C dev=%.3f host=%.3f\n", median(c.dev), median(c.host));
    printf("saving_dev: B=%.1f%% C=%.1f%%\n", 100.0 * (median(a.dev) - median(b.dev)) / median(a.dev),
           100.0 * (median(a.dev) - median(c.dev)) / median(a.dev));
    printf("max_abs_diff: A-vs-B=%.6f A-vs-C=%.6f\n", max_b, max_c);
    printf("extra_mem_mb=%.1f\n", extra_mb);

    CK(aclrtFree(ra)); CK(aclrtFree(rb)); CK(aclrtFree(rca)); CK(aclrtFree(rcb));
    CK(aclrtFree(rcc)); CK(aclrtFree(rbp));
    aclDestroyTensor(A); aclDestroyTensor(B); aclDestroyTensor(C_a);
    aclDestroyTensor(Bp); aclDestroyTensor(C_b); aclDestroyTensor(C_c);
    aclDestroyIntArray(pad); aclDestroyScalar(zero);
    CK(aclrtDestroyStream(st));
    aclrtResetDevice(0);
    aclnnFinalize();
    aclFinalize();
    return 0;
}