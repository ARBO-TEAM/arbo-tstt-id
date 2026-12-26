cmake_minimum_required(VERSION 3.22.1)
project(arbo_tstt_android LANGUAGES C)

set(TSTT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tstt" CACHE PATH "Path to spelabs-ai/tstt source checkout")

if(NOT EXISTS "${TSTT_SOURCE_DIR}/src/tstt.h")
    message(FATAL_ERROR "tstt source not found at TSTT_SOURCE_DIR='${TSTT_SOURCE_DIR}' (missing src/tstt.h)")
endif()

set(TSTT_COMMON_SOURCES
    "${TSTT_SOURCE_DIR}/src/frontend.c"
    "${TSTT_SOURCE_DIR}/src/model.c"
    "${TSTT_SOURCE_DIR}/src/wav.c"
    "${TSTT_SOURCE_DIR}/src/dispatch.c"
    "${TSTT_SOURCE_DIR}/src/threads.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/tstt_jni.c"
)

set(TSTT_COMMON_FLAGS
    -O3
    -std=c99
    -Wall
    -Wextra
    -Wno-unused-function
    -fPIC
    -DTSTT_COHERE
    -DTSTT_WHISPER
)

set(TSTT_KERNEL_FLAGS
    -O2
    -fno-tree-vectorize
    -std=c99
    -fPIC
    -DTSTT_WHISPER
)

function(add_tstt_kernel target source_rel)
    add_library(${target} OBJECT "${TSTT_SOURCE_DIR}/${source_rel}")
    target_include_directories(${target} PRIVATE "${TSTT_SOURCE_DIR}/src")
    target_compile_options(${target} PRIVATE ${TSTT_KERNEL_FLAGS} ${ARGN})
endfunction()

if(ANDROID_ABI STREQUAL "arm64-v8a")
    list(APPEND TSTT_COMMON_FLAGS -DTSTT_DISPATCH_ARM64 -march=armv8-a)
    add_tstt_kernel(k_neon src/kernels.c
        -march=armv8-a -DTSTT_NO_DOTPROD -DTSTT_EMIT_ARM64_TABLES -DTSTT_KNAME=tstt_kernels_neon)
    add_tstt_kernel(k_dotprod src/kernels_arm64_sdot.c
        -march=armv8.2-a+dotprod -DTSTT_KNAME=tstt_kernels_dotprod)
    add_tstt_kernel(k_fp16 src/kernels_arm64_fp16.c
        -march=armv8.2-a+dotprod+fp16 -DTSTT_KNAME=tstt_kernels_fp16)
    set(TSTT_KERNEL_OBJECTS
        $<TARGET_OBJECTS:k_neon>
        $<TARGET_OBJECTS:k_dotprod>
        $<TARGET_OBJECTS:k_fp16>
    )
elseif(ANDROID_ABI STREQUAL "x86_64")
    list(APPEND TSTT_COMMON_FLAGS -DTSTT_DISPATCH_X86)
    add_tstt_kernel(k_base src/kernels.c
        -DTSTT_KNAME=tstt_kernels_base)
    add_tstt_kernel(k_avx2 src/kernels.c
        -mavx2 -mfma -DTSTT_EMIT_X86_VNNI_TABLE -DTSTT_KNAME=tstt_kernels_avx2)
    add_tstt_kernel(k_vnni src/kernels_x86_vnni.c
        -mavx2 -mfma -mavxvnni -DTSTT_KNAME=tstt_kernels_vnni)
    add_tstt_kernel(k_avx512 src/kernels_x86_avx512.c
        -mavx2 -mfma -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vnni -DTSTT_KNAME=tstt_kernels_avx512)
    set(TSTT_KERNEL_OBJECTS
        $<TARGET_OBJECTS:k_base>
        $<TARGET_OBJECTS:k_avx2>
        $<TARGET_OBJECTS:k_vnni>
        $<TARGET_OBJECTS:k_avx512>
    )
else()
    # Upstream src/simd.h uses AArch64-only intrinsics in its __ARM_NEON branch;
    # compile k_default with TSTT_SCALAR on 32-bit ARM while keeping pthreads active.
    add_tstt_kernel(k_default src/kernels.c -DTSTT_SCALAR)
    set(TSTT_KERNEL_OBJECTS $<TARGET_OBJECTS:k_default>)
endif()

add_library(tstt SHARED
    ${TSTT_COMMON_SOURCES}
    ${TSTT_KERNEL_OBJECTS}
)
target_include_directories(tstt PRIVATE "${TSTT_SOURCE_DIR}/src")
target_compile_options(tstt PRIVATE ${TSTT_COMMON_FLAGS})
target_link_options(tstt PRIVATE -Wl,-z,max-page-size=16384)

target_link_libraries(tstt PRIVATE m)
find_library(LOG_LIB log)
if(LOG_LIB)
    target_link_libraries(tstt PRIVATE "${LOG_LIB}")
endif()
