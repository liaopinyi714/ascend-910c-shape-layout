/*
 * gmm_bench.cpp —— E6 跨算子：GroupedMatmul（8 组，M=512, K=512）
 * 用法: ./gmm_bench <N> [iters]
 * 目标: N=4096（对齐）vs N=4032（N%128=64）的 aiv/Mix/fix/dur。
 * 说明: x/w/y 均为 8 个 tensor 的 list，splitItem=0（输出多 tensor）。
 */
#include <acl/acl.h>
#include "aclnnop/aclnn_grouped_matmul.h"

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
#define ACK(call)                                                                  \
    do {                                                                           \
        aclnnStatus _s = (call);                                                   \
        if (_s != 0) {                                                             \
            fprintf(stderr, "[FATAL] %s:%d %s -> %d\n", __FILE__, __LINE__, #call, \
                    (int)_s);                                                      \
            return 3;                                                              \
        }                                                                          \
    } while (0)

static const int G = 8, M = 512, K = 512;

static aclTensor *mk2(int64_t d0, int64_t d1, void *p)
{
    int64_t shape[2] = {d0, d1};
    int64_t stride[2] = {d1, 1};
    return aclCreateTensor(shape, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shape, 2, p);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s N [iters]\n", argv[0]);
        return 1;
    }
    const int64_t N = atoll(argv[1]);
    const int iters = (argc >= 3) ? atoi(argv[2]) : 3;

    CK(aclInit(nullptr));
    ACK(aclnnInit(nullptr));
    CK(aclrtSetDevice(0));
    aclrtStream st = nullptr;
    CK(aclrtCreateStream(&st));

    const size_t xsz = (size_t)M * K * 2;
    const size_t wsz = (size_t)K * N * 2;
    const size_t ysz = (size_t)M * N * 2;
    std::vector<void *> dx(G), dw(G), dy(G);
    for (int i = 0; i < G; ++i) {
        CK(aclrtMalloc(&dx[i], xsz, ACL_MEM_MALLOC_HUGE_FIRST));
        CK(aclrtMalloc(&dw[i], wsz, ACL_MEM_MALLOC_HUGE_FIRST));
        CK(aclrtMalloc(&dy[i], ysz, ACL_MEM_MALLOC_HUGE_FIRST));
        std::vector<uint16_t> zx(xsz / 2, 0), zw(wsz / 2, 0);
        CK(aclrtMemcpy(dx[i], xsz, zx.data(), xsz, ACL_MEMCPY_HOST_TO_DEVICE));
        CK(aclrtMemcpy(dw[i], wsz, zw.data(), wsz, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    for (int it = 0; it < iters; ++it) {
        aclTensor *xt[G], *wt[G], *yt[G];
        for (int i = 0; i < G; ++i) {
            xt[i] = mk2(M, K, dx[i]);
            wt[i] = mk2(K, N, dw[i]);
            yt[i] = mk2(M, N, dy[i]);
        }
        aclTensorList *xl = aclCreateTensorList(xt, G);
        aclTensorList *wl = aclCreateTensorList(wt, G);
        aclTensorList *yl = aclCreateTensorList(yt, G);
        uint64_t ws = 0;
        aclOpExecutor *ex = nullptr;
        ACK(aclnnGroupedMatmulGetWorkspaceSize(xl, wl, nullptr, nullptr, nullptr, nullptr, nullptr,
                                               nullptr, 0, yl, &ws, &ex));
        void *wsp = nullptr;
        CK(aclrtMalloc(&wsp, ws > 0 ? (size_t)ws : 1, ACL_MEM_MALLOC_HUGE_FIRST));
        ACK(aclnnGroupedMatmul(wsp, ws, ex, st));
        CK(aclrtSynchronizeStream(st));
        if (wsp) CK(aclrtFree(wsp));
        for (int i = 0; i < G; ++i) {
            aclDestroyTensor(xt[i]);
            aclDestroyTensor(wt[i]);
            aclDestroyTensor(yt[i]);
        }
        aclDestroyTensorList(xl);
        aclDestroyTensorList(wl);
        aclDestroyTensorList(yl);
    }
    printf("gmm_bench N=%lld iters=%d done\n", (long long)N, iters);

    for (int i = 0; i < G; ++i) {
        CK(aclrtFree(dx[i]));
        CK(aclrtFree(dw[i]));
        CK(aclrtFree(dy[i]));
    }
    CK(aclrtDestroyStream(st));
    aclrtResetDevice(0);
    aclnnFinalize();
    aclFinalize();
    return 0;
}