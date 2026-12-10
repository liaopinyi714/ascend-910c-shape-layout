/*
 * stride_copy.cpp —— Ascend C 微基准：固定逻辑行宽 width，改变物理行跨度 stride。
 * 目的：分离“N 本身”与“ND 行跨度”对 MTE2 搬运的影响（aclnn 层非连续 stride 被拒，
 * 见 bmm_bench 的 561103 门禁）。
 *
 * 编译（服务器）：
 *   bisheng -xcce --cce-aicore-arch=dav-c220 -O2 -c stride_copy.cpp -o stride_copy.o \
 *     -I$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/basic_api \
 *     -I$ASCEND_HOME_PATH/aarch64-linux/include
 *   bisheng -xcce --cce-aicore-arch=dav-c220 -O2 -shared stride_copy.cpp -o stride_copy.so ...
 */
#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void stride_copy(GM_ADDR src, GM_ADDR dst,
                                                  uint32_t rows, uint32_t width,
                                                  uint32_t stride)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, width * 2);
    LocalTensor<half> t = buf.Get<half>();

    uint32_t core = GetBlockIdx();
    uint32_t cores = GetBlockNum();
    for (uint32_t r = core; r < rows; r += cores) {
        GlobalTensor<half> gs;
        GlobalTensor<half> gd;
        gs.SetGlobalBuffer((__gm__ half *)src + (uint64_t)r * stride, width);
        gd.SetGlobalBuffer((__gm__ half *)dst + (uint64_t)r * width, width);
        DataCopy(t, gs, width);
        DataCopy(gd, t, width);
    }
}