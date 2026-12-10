/*
 * bmm_bench.cpp —— 跨算子 A：BatchMatMul（默认 batch=16, M=512, K=4096）
 * 用法: ./bmm_bench <N> [iters] [M] [K] [batch]
 * 目标: N=4096（对齐）vs N=4032（N%128=64）的 aiv/Mix/fix/dur；
 *       M/K/batch 可覆盖，用于反推 tiling 字段位置（配合 launch_hook.so）。
 */
#include <acl/acl.h>
#include "aclnnop/aclnn_batch_matmul.h"

#include <cstdint>
#include <algorithm>
#include <chrono>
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
#define ACK(call)                                                                  \
    do {                                                                           \
        aclnnStatus _s = (call);                                                   \
        if (_s != 0) {                                                             \
            fprintf(stderr, "[FATAL] %s:%d %s -> %d\n", __FILE__, __LINE__, #call, \
                    (int)_s);                                                      \
            return 3;                                                              \
        }                                                                          \
    } while (0)

static int BA = 16, M = 512, K = 4096;

static const size_t ALIGN2M = (size_t)2 << 20;

/* 显式 2MB 对齐：多分配 2MB，返回对齐后的指针，raw 用于 free。
 * 目的：排除 aclrtMalloc 返回基址随机性对 MTE2 的混杂（评议 2026-12-10）。 */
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

static void print_addr(const char *name, void *p)
{
    uintptr_t v = (uintptr_t)p;
    fprintf(stderr, "addr %s=%p mod512=%zu mod4K=%zu mod2M=%zu\n",
            name, p, v & 511u, v & 4095u, v & (ALIGN2M - 1));
}

static aclTensor *mk3(int64_t d0, int64_t d1, int64_t d2, void *p, int64_t stride2 = -1)
{
    int64_t shape[3] = {d0, d1, d2};
    int64_t s2 = (stride2 > 0) ? stride2 : d2;  /* 逻辑 N 与物理行跨度分离 */
    int64_t stride[3] = {d1 * s2, s2, 1};
    int64_t storageShape[3] = {d0, d1, s2};     /* 实际分配 [batch, K, N_stride] */
    return aclCreateTensor(shape, 3, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, storageShape, 3, p);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s N [iters] [M] [K] [batch] [N_stride]\n", argv[0]);
        return 1;
    }
    const int64_t N = atoll(argv[1]);
    const int iters = (argc >= 3) ? atoi(argv[2]) : 3;
    if (argc >= 4) M = atoi(argv[3]);
    if (argc >= 5) K = atoi(argv[4]);
    if (argc >= 6) BA = atoi(argv[5]);
    const int64_t N_stride = (argc >= 7) ? atoll(argv[6]) : N;  /* 物理行跨度（默认 tight=N） */

    CK(aclInit(nullptr));
    ACK(aclnnInit(nullptr));
    CK(aclrtSetDevice(0));
    aclrtStream st = nullptr;
    CK(aclrtCreateStream(&st));

    const size_t asz = (size_t)BA * M * K * 2;
    const size_t bsz = (size_t)BA * K * (size_t)N_stride * 2;
    const size_t csz = (size_t)BA * M * N * 2;
    void *ra = nullptr, *rb = nullptr, *rc = nullptr;
    void *da = dev_malloc_aligned(asz, &ra);
    void *db = dev_malloc_aligned(bsz, &rb);
    void *dc = dev_malloc_aligned(csz, &rc);
    print_addr("A", da);
    print_addr("B", db);
    print_addr("C", dc);
    std::vector<uint16_t> za(asz / 2, 0), zb(bsz / 2, 0);
    CK(aclrtMemcpy(da, asz, za.data(), asz, ACL_MEMCPY_HOST_TO_DEVICE));
    CK(aclrtMemcpy(db, bsz, zb.data(), bsz, ACL_MEMCPY_HOST_TO_DEVICE));

    std::vector<double> times;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        aclTensor *A = mk3(BA, M, K, da);
        aclTensor *B = mk3(BA, K, N, db, N_stride);
        aclTensor *C = mk3(BA, M, N, dc);
        uint64_t ws = 0;
        aclOpExecutor *ex = nullptr;
        ACK(aclnnBatchMatMulGetWorkspaceSize(A, B, C, 0, &ws, &ex));
        void *wsp = nullptr;
        CK(aclrtMalloc(&wsp, ws > 0 ? (size_t)ws : 1, ACL_MEM_MALLOC_HUGE_FIRST));
        ACK(aclnnBatchMatMul(wsp, ws, ex, st));
        CK(aclrtSynchronizeStream(st));
        if (wsp) CK(aclrtFree(wsp));
        aclDestroyTensor(A);
        aclDestroyTensor(B);
        aclDestroyTensor(C);
        times.push_back(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count());
    }
    const double first_ms = times.empty() ? 0.0 : times[0];
    std::vector<double> steady(times.begin() + (times.size() > 1 ? 1 : 0), times.end());
    std::sort(steady.begin(), steady.end());
    const double steady_ms = steady.empty() ? first_ms : steady[steady.size() / 2];
    std::sort(times.begin(), times.end());
    printf("bmm_bench N=%lld iters=%d median_ms=%.3f first_ms=%.3f steady_ms=%.3f "
           "min_ms=%.3f max_ms=%.3f done\n",
           (long long)N, iters, times[times.size()/2], first_ms, steady_ms,
           times.front(), times.back());

    CK(aclrtFree(ra));
    CK(aclrtFree(rb));
    CK(aclrtFree(rc));
    CK(aclrtDestroyStream(st));
    aclrtResetDevice(0);
    aclnnFinalize();
    aclFinalize();
    return 0;
}