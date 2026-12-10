# Ascend 910C matrix multiplication: shape and layout measurements

This artifact contains benchmark sources and measurement data from *Separating Shape and Layout Costs in Ascend 910C Matrix Multiplication*. The main experiments use one Ascend 910C device, CANN 9.1.0, FP16 inputs, and one stream.

## Recompute the main results

Run the following command from the repository root with Python 3.9 or later:

    python3 reproduce.py

The script uses only the Python standard library. It recomputes the contiguous BMM width comparison, the fixed-width task decomposition, the BMM–Softmax task sequence and timing, and the padding timing. Archived measurements are used so the recomputation needs no accelerator.

The script reads the latest operator-summary export in each profiled run, sorts tasks by start time, and deduplicates by task ID, start time, and duration. It sums tasks within a call before taking a median across calls. The instrumented task sums exclude gaps between tasks. The five-round device-event and synchronized host summaries come from a separate timing run.

## Data and source files

Paths in the table are relative to `bench/auto/results` (profiler evidence and shape tables) or `bench/t1/results` (timing runs).

| Experiment | Data | Benchmark source under `bench/t1` |
| --- | --- | --- |
| MatMul shapes and dimension controls | `whitebox_large_20261208T192457Z/stage_extract_median_v34.csv`, `stage_e1e2_v34.csv`, `stage_e5ab_v34.csv` | `gemm_bench.cpp` |
| Contiguous BMM, independent shapes, and widths near 8192 | `stage_bmm_aligned_v34.csv`, `stage_bmm_natural_v34.csv`, `raw_indep_20261211.tar.gz`, `bmm_independent_20261211.csv`, `raw_wide_20261211.tar.gz`, `bmm_wide_device_20261211.csv` | `bmm_bench.cpp`, `launch_hook.c` |
| Fixed logical width and independent copy | `raw_indep_20261211.tar.gz`, `bmm_repeat_20261211.csv`, `stride_mte2_20261211.csv` | `bmm_bench.cpp`, `bmm_repeat.py`, `stride_copy_cmake/` |
| Equivalent-output BMM padding | `bmm_pad_fair_repeat_20261211.csv` | `bmm_pad_fair.cpp` |
| Equivalent-output BMM–Softmax chain | `bmm_chain_v3_20261211.csv`, `raw_chain_20261211.tar.gz` | `bmm_chain.cpp` |
| Grouped multiplication and synthetic convolution | `stage_crossop_parts_v34.csv`, `raw_crossop_20261210.tar.gz` | `gmm_bench.cpp`, `conv_bench.cpp` |
| MobileNetV2 convolution context | `mobilenetv2_npu_trace_20261211.csv`, `raw_mobilenetv2_20261211.tar.gz` | `mobilenetv2_trace.py` |

The selected BMM launch records are in `bench/t1/results/tiling_dump_20261210/`. To regenerate task-counter summaries, expand the profiler archives into one directory and pass that directory and an output CSV path to `bench/auto/extract_crossop_parts.py`.

## Run the BMM probes on Ascend

Load the local CANN 9.1.0 toolkit environment. On the original system this used `source ~/Ascend/ascend-toolkit/set_env.sh`. Verify that `ASCEND_HOME_PATH` points to the toolkit installation. Build from `bench/t1`:

    for bench in bmm_bench bmm_chain bmm_pad_fair; do
      g++ -O2 -std=c++17 -pthread -I"$ASCEND_HOME_PATH/include" \
        -o "$bench" "$bench.cpp" -L"$ASCEND_HOME_PATH/lib64" \
        -lascendcl -lopapi_nn -lopapi_math -lnnopbase
    done

    ./bmm_chain 4032 4096 5
    ./bmm_pad_fair 4100 4352 5
    ./bmm_bench 4032 5 512 4096 16 4032
    ./bmm_bench 4032 5 512 4096 16 4096
    ./bmm_bench 4032 5 512 4096 16 4160

For a separate device and runtime profile of the chain, collect one run with two timed calls per path:

    msprof --output=/tmp/bmm-chain-profile --ascendcl=on --runtime-api=on \
      --task-time=on ./bmm_chain 4032 4096 2

The included profiler archive contains operator-summary exports. An API timeline collected on a new run can help examine the difference between the device-event and synchronized host intervals.
