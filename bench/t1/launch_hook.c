/*
 * launch_hook.c —— 拦截 launch API，dump kernel 参数区的原始 u32，用于定位运行时 tiling。
 *
 * 用法:
 *   LD_PRELOAD=./launch_hook.so ./bmm_bench 4032 1
 *   LD_PRELOAD=./launch_hook.so ./gmm_bench_big 4032 1
 *   LD_PRELOAD=./launch_hook.so ./conv_bench2 128 1280 1280 1
 *
 * 背景: aclrtLaunchKernelWithHostArgs 的 hostArgs 是 kernel 参数数组，前面是若干 tensor
 *       指针（8B 对齐），tiling 结构紧随其后。tiling 的起点偏移随 kernel 参数个数变化，
 *       不能硬编码。这里从 offset 0 起 dump 足够长的窗口，再与 kernel_tiling.h 里
 *       TCubeTiling 的字段值（如 usedCoreNum=20）对齐反推起点。
 *       参考: ascendc/include/highlevel_api/kernel_tiling/kernel_tiling.h
 *             struct TCubeTiling { int32_t usedCoreNum, M, N, Ka, Kb, singleCoreM, ... }
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

#define MAX_DUMP 1024  /* 最多打印 1024 个 u32 = 4KB，覆盖 GroupedMatmul 的多组 tiling */

static int cnt_v2 = 0, cnt_host = 0, cnt_v1 = 0;

typedef int (*f_gname)(void *, uint32_t, char *);

static void dump_args(const char *tag, void *fh, uint32_t nb, const void *args, size_t sz)
{
    char name[128] = {0};
    static f_gname gn = NULL;
    if (!gn) gn = (f_gname)dlsym(RTLD_DEFAULT, "aclrtGetFunctionName");
    if (gn && fh) gn(fh, sizeof(name), name);
    fprintf(stderr, "[%s] func=%s blocks=%u argsSize=%zu args=%p\n",
            tag, name[0] ? name : "?", nb, sz, args);
    if (!args || sz < 16) return;
    int n = (int)(sz / 4);
    if (n > MAX_DUMP) n = MAX_DUMP;
    const uint32_t *u = (const uint32_t *)args;
    /* 每行 8 个，带 u32 下标，便于与 TCubeTiling 字段对齐 */
    for (int i = 0; i < n; i += 8) {
        fprintf(stderr, "  u32[%02d]:", i);
        for (int j = i; j < i + 8 && j < n; ++j) fprintf(stderr, " %u", u[j]);
        fprintf(stderr, "\n");
    }
    /* 旧口径：offset 40（5 个 8B 指针）之后的首个窗口，保留对照 */
    if (sz >= 96) {
        const uint32_t *v = (const uint32_t *)((const char *)args + 40);
        fprintf(stderr, "  off40[0..23]:");
        for (int i = 0; i < 24; ++i) fprintf(stderr, " %u", v[i]);
        fprintf(stderr, "\n");
    }
}

typedef int (*f_v2)(void *, uint32_t, const void *, size_t, void *, void *);
int aclrtLaunchKernelV2(void *fh, uint32_t nb, const void *args, size_t sz, void *cfg, void *st)
{
    static f_v2 real = NULL;
    if (!real) real = (f_v2)dlsym(RTLD_NEXT, "aclrtLaunchKernelV2");
    if (cnt_v2 < 8) { dump_args("LV2", fh, nb, args, sz); cnt_v2++; }
    return real(fh, nb, args, sz, cfg, st);
}

typedef int (*f_host)(void *, uint32_t, void *, void *, void *, size_t, void *, size_t);
int aclrtLaunchKernelWithHostArgs(void *fh, uint32_t nb, void *st, void *cfg, void *hostArgs,
                                  size_t argsSize, void *ph, size_t phNum)
{
    static f_host real = NULL;
    if (!real) real = (f_host)dlsym(RTLD_NEXT, "aclrtLaunchKernelWithHostArgs");
    if (cnt_host < 8) { dump_args("LHOST", fh, nb, hostArgs, argsSize); cnt_host++; }
    return real(fh, nb, st, cfg, hostArgs, argsSize, ph, phNum);
}

typedef int (*f_v1)(const char *, const void *, size_t, void *);
int aclrtLaunchKernel(const char *name, const void *args, size_t sz, void *st)
{
    static f_v1 real = NULL;
    if (!real) real = (f_v1)dlsym(RTLD_NEXT, "aclrtLaunchKernel");
    if (cnt_v1 < 8) { dump_args("LV1", NULL, 0, args, sz); cnt_v1++; }
    return real(name, args, sz, st);
}