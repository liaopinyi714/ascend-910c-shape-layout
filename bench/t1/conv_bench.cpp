/*
 * conv_bench.cpp —— E6 跨算子：Conv2d（NCHW，fp16）
 * 用法: ./conv_bench <Cout> <H> <W> [iters]
 * 固定: N=1, C=64, kernel=3x3, stride=1, pad=1；H/W 由参数给出
 * 目的: C_out=128（对齐）vs 96（N 侧非对齐）的 aiv/Mix/fix/dur。
 */
#include <acl/acl.h>
#include "aclnnop/aclnn_convolution.h"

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

static const int N = 1, C = 64, H = 128, W = 128, KH = 3, KW = 3;

static aclTensor *mk4(int64_t d0, int64_t d1, int64_t d2, int64_t d3, void *p)
{
    int64_t shape[4] = {d0, d1, d2, d3};
    int64_t stride[4] = {d1 * d2 * d3, d2 * d3, d3, 1};
    return aclCreateTensor(shape, 4, ACL_FLOAT16, stride, 0, ACL_FORMAT_NCHW, shape, 4, p);
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s Cout H W [iters]\n", argv[0]);
        return 1;
    }
    const int64_t CO = atoll(argv[1]);
    const int64_t HH = atoll(argv[2]);
    const int64_t WW = atoll(argv[3]);
    const int iters = (argc >= 5) ? atoi(argv[4]) : 3;

    CK(aclInit(nullptr));
    ACK(aclnnInit(nullptr));
    CK(aclrtSetDevice(0));
    aclrtStream st = nullptr;
    CK(aclrtCreateStream(&st));

    const size_t isz = (size_t)N * C * HH * WW * 2;
    const size_t wsz = (size_t)CO * C * KH * KW * 2;
    const size_t osz = (size_t)N * CO * HH * WW * 2;
    void *di = nullptr, *dw = nullptr, *db = nullptr, *do_ = nullptr;
    CK(aclrtMalloc(&di, isz, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dw, wsz, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&db, (size_t)CO * 2, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&do_, osz, ACL_MEM_MALLOC_HUGE_FIRST));
    std::vector<uint16_t> zero(isz / 2, 0);
    CK(aclrtMemcpy(di, isz, zero.data(), isz, ACL_MEMCPY_HOST_TO_DEVICE));
    std::vector<uint16_t> zc(wsz / 2, 0);
    CK(aclrtMemcpy(dw, wsz, zc.data(), wsz, ACL_MEMCPY_HOST_TO_DEVICE));
    std::vector<uint16_t> zb((size_t)CO, 0);
    CK(aclrtMemcpy(db, (size_t)CO * 2, zb.data(), (size_t)CO * 2, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t strideArr[2] = {1, 1};
    int64_t padArr[2] = {1, 1};
    int64_t dilArr[2] = {1, 1};
    int64_t outPad[2] = {0, 0};
    aclIntArray *sa = aclCreateIntArray(strideArr, 2);
    aclIntArray *pa = aclCreateIntArray(padArr, 2);
    aclIntArray *da = aclCreateIntArray(dilArr, 2);
    aclIntArray *oa = aclCreateIntArray(outPad, 2);

    for (int i = 0; i < iters; ++i) {
        aclTensor *in = mk4(N, C, HH, WW, di);
        aclTensor *wt = mk4(CO, C, KH, KW, dw);
        int64_t bshape[1] = {CO};
        int64_t bstride[1] = {1};
        aclTensor *bs = aclCreateTensor(bshape, 1, ACL_FLOAT16, bstride, 0, ACL_FORMAT_ND, bshape, 1, db);
        aclTensor *out = mk4(N, CO, HH, WW, do_);
        uint64_t ws = 0;
        aclOpExecutor *ex = nullptr;
        ACK(aclnnConvolutionGetWorkspaceSize(in, wt, bs, sa, pa, da, false, oa, 1, out, 0, &ws, &ex));
        void *wsp = nullptr;
        CK(aclrtMalloc(&wsp, ws > 0 ? (size_t)ws : 1, ACL_MEM_MALLOC_HUGE_FIRST));
        ACK(aclnnConvolution(wsp, ws, ex, st));
        CK(aclrtSynchronizeStream(st));
        if (wsp) CK(aclrtFree(wsp));
        aclDestroyTensor(in);
        aclDestroyTensor(wt);
        aclDestroyTensor(bs);
        aclDestroyTensor(out);
    }
    printf("conv_bench Cout=%lld H=%lld W=%lld iters=%d done\n", (long long)CO, (long long)HH, (long long)WW, iters);

    aclDestroyIntArray(sa);
    aclDestroyIntArray(pa);
    aclDestroyIntArray(da);
    aclDestroyIntArray(oa);
    CK(aclrtFree(di));
    CK(aclrtFree(dw));
    CK(aclrtFree(db));
    CK(aclrtFree(do_));
    CK(aclrtDestroyStream(st));
    aclrtResetDevice(0);
    aclnnFinalize();
    aclFinalize();
    return 0;
}