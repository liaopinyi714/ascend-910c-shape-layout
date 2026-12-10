/*
 * gemm_bench.cpp —— 单 die GEMM 延迟基准（aclnnMatmul）
 *
 * 用途：为 P2 最小 T₁ 模型采集 shape → 延迟数据。
 * 不依赖 PyTorch，直接使用 CANN 9.1.0 的 aclnn op API。
 *
 * 编译（服务器侧）：
 *   source ~/Ascend/ascend-toolkit/set_env.sh
 *   make
 *
 * 运行：
 *   ./gemm_bench 4096 4096 4096 20
 *   ./gemm_bench 1024 1024 1024 50
 *
 * 输出 CSV：m,n,k,iters,median_s,best_s,mean_s,gflops
 */

#include <acl/acl.h>
#include "aclnnop/aclnn_matmul.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(call)                                                                   \
    do {                                                                           \
        aclError _e = (call);                                                       \
        if (_e != ACL_SUCCESS) {                                                    \
            fprintf(stderr, "[FATAL] %s:%d %s -> aclError %d\n",                  \
                    __FILE__, __LINE__, #call, (int)_e);                            \
            return 2;                                                               \
        }                                                                           \
    } while (0)

#define ACK(call)                                                                  \
    do {                                                                           \
        aclnnStatus _s = (call);                                                    \
        if (_s != 0) {                                                              \
            fprintf(stderr, "[FATAL] %s:%d %s -> aclnnStatus %d\n",               \
                    __FILE__, __LINE__, #call, (int)_s);                            \
            return 3;                                                               \
        }                                                                           \
    } while (0)

static double now_s(void)
{
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static void usage(const char *p)
{
    fprintf(stderr, "用法: %s <M> <N> <K> [iters] [device]\n", p);
}

int main(int argc, char **argv)
{
    if (argc < 4) { usage(argv[0]); return 1; }
    const int m = atoi(argv[1]);
    const int n = atoi(argv[2]);
    const int k = atoi(argv[3]);
    const int iters = (argc >= 5) ? atoi(argv[4]) : 20;
    const int dev = (argc >= 6) ? atoi(argv[5]) : 0;
    if (m <= 0 || n <= 0 || k <= 0 || iters <= 0 || dev < 0) { usage(argv[0]); return 1; }

    CK(aclInit(nullptr));
    ACK(aclnnInit(nullptr));
    CK(aclrtSetDevice(dev));
    aclrtStream stream = nullptr;
    CK(aclrtCreateStream(&stream));

    const size_t elem = 2;  /* FP16 */
    const size_t a_bytes = (size_t)m * k * elem;
    const size_t b_bytes = (size_t)k * n * elem;
    const size_t c_bytes = (size_t)m * n * elem;

    void *da = nullptr, *db = nullptr, *dc = nullptr;
    CK(aclrtMalloc(&da, a_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&db, b_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dc, c_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMemset(da, a_bytes, 0, a_bytes));
    CK(aclrtMemset(db, b_bytes, 0, b_bytes));
    CK(aclrtMemset(dc, c_bytes, 0, c_bytes));

    int64_t a_shape[2] = {m, k};
    int64_t b_shape[2] = {k, n};
    int64_t c_shape[2] = {m, n};
    int64_t a_stride[2] = {k, 1};
    int64_t b_stride[2] = {n, 1};
    int64_t c_stride[2] = {n, 1};

    aclTensor *A = aclCreateTensor(a_shape, 2, ACL_FLOAT16, a_stride, 0,
                                   ACL_FORMAT_ND, a_shape, 2, da);
    aclTensor *B = aclCreateTensor(b_shape, 2, ACL_FLOAT16, b_stride, 0,
                                   ACL_FORMAT_ND, b_shape, 2, db);
    aclTensor *C = aclCreateTensor(c_shape, 2, ACL_FLOAT16, c_stride, 0,
                                   ACL_FORMAT_ND, c_shape, 2, dc);
    if (!A || !B || !C) { fprintf(stderr, "aclCreateTensor 失败\n"); return 4; }

    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    ACK(aclnnMatmulGetWorkspaceSize(A, B, C, 0, &workspace_size, &executor));
    /* 默认 executor 是一次性的：第一次 aclnnMatmul 后会被析构。
     * 性能基准需要重复执行，因此显式设为可重复。 */
    ACK(aclSetAclOpExecutorRepeatable(executor));
    fprintf(stderr, "[info] workspace_size=%llu executor=%p\n",
            (unsigned long long)workspace_size, (void *)executor);

    void *workspace = nullptr;
    const size_t workspace_alloc = workspace_size > 0 ? (size_t)workspace_size : 1;
    CK(aclrtMalloc(&workspace, workspace_alloc, ACL_MEM_MALLOC_HUGE_FIRST));

    /* 预热 3 次 */
    for (int w = 0; w < 3; w++) {
        ACK(aclnnMatmul(workspace, workspace_size, executor, stream));
        CK(aclrtSynchronizeStream(stream));
    }

    /* 单次调用延迟：每次 enqueue 后同步（e2e 口径，含 host 同步下限） */
    std::vector<double> single_times;
    single_times.reserve(iters);
    for (int i = 0; i < iters; i++) {
        const double t0 = now_s();
        ACK(aclnnMatmul(workspace, workspace_size, executor, stream));
        CK(aclrtSynchronizeStream(stream));
        single_times.push_back(now_s() - t0);
    }

    /* 自适应批量测量：先探测 per_op，再定 iters 使每组总时间 >= TARGET_BATCH_S。
     * 单个 1/256 s 调度 tick 的相对误差因此 <1%，per_op 不再被量化成固定档位。 */
    const double TARGET_BATCH_S = 0.60;
    const int probe_n = 10;
    const double tp0 = now_s();
    for (int i = 0; i < probe_n; i++) {
        ACK(aclnnMatmul(workspace, workspace_size, executor, stream));
    }
    CK(aclrtSynchronizeStream(stream));
    const double probe_per_op = (now_s() - tp0) / probe_n;

    int batch_iters = (int)std::ceil(TARGET_BATCH_S / std::max(probe_per_op, 1e-9));
    if (batch_iters < 8) batch_iters = 8;
    if (batch_iters > 200000) batch_iters = 200000;

    auto measure_group = [&](int n) -> double {
        const double t0 = now_s();
        for (int i = 0; i < n; i++) {
            ACK(aclnnMatmul(workspace, workspace_size, executor, stream));
        }
        CK(aclrtSynchronizeStream(stream));
        return (now_s() - t0) / n;
    };

    std::vector<double> batch_times;
    const int batch_groups = 5;
    for (int g = 0; g < batch_groups; g++) {
        batch_times.push_back(measure_group(batch_iters));
    }

    /* 跨 iters 自检：同一 shape 用 I/2 与 2I 再测，偏差 >5% 判 SUSPECT。
     * 旧版固定小 iters 时 per_op 会被 3.90625 ms 调度 tick 量化，
     * 跨 iters 偏差可达 38%；这条检查能自动识别这类伪象。 */
    const int alt1 = std::max(8, batch_iters / 2);
    const int alt2 = std::min(400000, batch_iters * 2);
    const double alt1_per = measure_group(alt1);
    const double alt2_per = measure_group(alt2);

    std::sort(single_times.begin(), single_times.end());
    std::sort(batch_times.begin(), batch_times.end());
    const double single_median = single_times[single_times.size() / 2];
    const double single_best = single_times.front();
    const double batch_per_op = batch_times[batch_times.size() / 2];
    const double batch_total = batch_per_op * batch_iters;
    const double flops = 2.0 * m * n * k;

    double cross_dev = 0.0;
    if (batch_per_op > 0) {
        cross_dev = std::max(cross_dev, std::fabs(alt1_per - batch_per_op) / batch_per_op);
        cross_dev = std::max(cross_dev, std::fabs(alt2_per - batch_per_op) / batch_per_op);
    }
    const char *quant_flag = (cross_dev > 0.05) ? "SUSPECT" : "OK";

    printf("m,n,k,iters,iters_auto,single_median_s,single_best_s,batch_per_op_s,batch_total_s,gflops_single,gflops_batch,cv_iters,quant_flag\n");
    printf("%d,%d,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.3f,%.3f,%.6f,%s\n",
           m, n, k, iters, batch_iters, single_median, single_best, batch_per_op, batch_total,
           flops / single_median / 1e9, flops / batch_per_op / 1e9, cross_dev, quant_flag);

    aclDestroyTensor(A);
    aclDestroyTensor(B);
    aclDestroyTensor(C);
    if (workspace) CK(aclrtFree(workspace));
    CK(aclrtFree(da));
    CK(aclrtFree(db));
    CK(aclrtFree(dc));
    CK(aclrtDestroyStream(stream));
    aclrtResetDevice(dev);
    aclnnFinalize();
    aclFinalize();
    return 0;
}