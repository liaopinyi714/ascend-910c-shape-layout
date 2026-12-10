/* 官方 ACLRT_LAUNCH_KERNEL 方式启动 stride_copy（host stub 由 ascendc_library 生成）。 */
#include <acl/acl.h>

#include "aclrtlaunch_stride_copy.h"

#include <algorithm>
#include <chrono>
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

static double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv)
{
    const int rows = (argc >= 2) ? atoi(argv[1]) : 4096;
    const int width = (argc >= 3) ? atoi(argv[2]) : 4032;
    const int strides[] = {width, 4096, 4160};

    CK(aclInit(nullptr));
    CK(aclrtSetDevice(0));
    aclrtStream st = nullptr;
    CK(aclrtCreateStream(&st));

    printf("ACLRT_LAUNCH_KERNEL, rows=%d width=%d\n", rows, width);
    for (int si = 0; si < 3; ++si) {
        const int stride = strides[si];
        const size_t ssz = (size_t)rows * stride * 2;
        const size_t dsz = (size_t)rows * width * 2;
        void *ds = nullptr, *dd = nullptr;
        CK(aclrtMalloc(&ds, ssz, ACL_MEM_MALLOC_HUGE_FIRST));
        CK(aclrtMalloc(&dd, dsz, ACL_MEM_MALLOC_HUGE_FIRST));
        std::vector<uint16_t> hs(ssz / 2, 0x2C00);
        CK(aclrtMemcpy(ds, ssz, hs.data(), ssz, ACL_MEMCPY_HOST_TO_DEVICE));
        CK(aclrtMemset(dd, dsz, 0, dsz));

        CK(ACLRT_LAUNCH_KERNEL(stride_copy)(20, st, ds, dd, (uint32_t)rows,
                                            (uint32_t)width, (uint32_t)stride));
        CK(aclrtSynchronizeStream(st));

        aclrtEvent e0 = nullptr, e1 = nullptr;
        CK(aclrtCreateEvent(&e0));
        CK(aclrtCreateEvent(&e1));
        std::vector<double> ts;
        for (int it = 0; it < 5; ++it) {
            CK(aclrtRecordEvent(e0, st));
            CK(ACLRT_LAUNCH_KERNEL(stride_copy)(20, st, ds, dd, (uint32_t)rows,
                                                (uint32_t)width, (uint32_t)stride));
            CK(aclrtRecordEvent(e1, st));
            CK(aclrtSynchronizeStream(st));
            float ms = 0.0f;
            CK(aclrtEventElapsedTime(&ms, e0, e1));
            ts.push_back(ms);
        }
        std::vector<uint16_t> hd(dsz / 2);
        CK(aclrtMemcpy(hd.data(), dsz, dd, dsz, ACL_MEMCPY_DEVICE_TO_HOST));
        uint64_t bad = 0;
        for (size_t i = 0; i < hd.size(); ++i) {
            if (hd[i] != 0x2C00) bad++;
        }
        printf("stride=%d median_ms=%.4f bad=%llu\n", stride, median(ts),
               (unsigned long long)bad);
        aclrtDestroyEvent(e0);
        aclrtDestroyEvent(e1);
        CK(aclrtFree(ds));
        CK(aclrtFree(dd));
    }
    CK(aclrtDestroyStream(st));
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
