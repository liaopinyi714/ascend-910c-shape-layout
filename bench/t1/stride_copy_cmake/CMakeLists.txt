cmake_minimum_required(VERSION 3.16)
project(stride_copy_lib CXX)
set(CMAKE_CXX_STANDARD 17)

# 官方 Ascend C kernel 工程（CANN 自带 ascendc.cmake）
include($ENV{ASCEND_HOME_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(stride_copy_lib SHARED stride_copy.cpp)
