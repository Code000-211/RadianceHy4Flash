# libr4d_hy4flash -- minimal RDNA4 (gfx12xx) kernel library for Hy4-flash (with Vision,
# Control Vectors, and Calibration/Quantisation support).
#
# Built in radiance's tree, or standalone against an installed radiance:
#   cmake -S libr4d_hy4flash -B build -DCMAKE_PREFIX_PATH=<radiance prefix>
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libr4d_hy4flash LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(R4D_GPU_TARGETS "^gfx12")
if(NOT R4D_GPU_TARGETS)
  message(STATUS
    "libr4d_hy4flash: RDNA4 (gfx12xx) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

set(R4D_UNITS
  # Hy4-flash MLA + Sinks + KV streaming
  "r4d_mla_sink|"
  "r4d_mla_kv_bf16|"
  "r4d_attn_kv_sink_h256|"
  "r4d_kv_resolve|"
  # Hy4-flash Sparse Indexer / QSA / DSA
  "r4d_idx_pool_gated_f32|"
  "r4d_idx_score_bf16|"
  "r4d_qsa_work_bf16|"
  "r4d_qsa_work_pool_tail_bf16|"
  "r4d_qsa_tail_store_bf16|"
  "r4d_qsa_select_bf16|"
  "r4d_dsa|"
  # Hy4-flash Engram, iHC, DFly2, index utilities
  "r4d_engram_bf16|"
  "r4d_ihc_bf16|"
  "r4d_dfly|"
  "r4d_rowtopk_bf16|"
  "r4d_idx_util|"
  # Hy4-flash MoE, Router, W2, Keyed Buffers
  "r4d_moe|"
  "r4d_moe_iqr|"
  "r4d_glm|"
  "r4d_keyed|"
  # Hy4-flash GEMMs (BF16, i8/IQ8R, IQR trellis, lm_head)
  "r4d_gemm_bf16_nt_m16|"
  "r4d_gemm_bf16_nt_m64|"
  "r4d_gemm_bf16_nt_tiled|"
  "r4d_gemm_fp8a8|"
  "r4d_gemm_fp8a16_nt_m1|"
  "r4d_gemm_iqr|"
  "r4d_gemm_iqr_p1|"
  "r4d_gemm_iqr_p2|"
  "r4d_gemm_iqr_p3|"
  # Quantisation & fused producers + calibration
  "r4d_quant_act_fp8|"
  "r4d_fused_quant_fp8|"
  "r4d_rmsnorm_quant_i8|"
  "r4d_gram_accum_fp8|"
  # TP2/TP4 Collectives
  "r4d_ar_entry|"
  "r4d_ar_ihc_junction|"
  "r4d_ar_gather_2rank|"
  "r4d_ar_gather_Nrank|"
  "r4d_ar_oneshot_2rank_exact|"
  "r4d_ar_oneshot_2rank_wht6|"
  "r4d_ar_oneshot_Nrank_exact|"
  "r4d_ar_twoshot_Nrank_exact|"
  "r4d_ar_twoshot_Nrank_ti8|"
  "r4d_ar_ln_had_quant_i8|"
  # Model primitives, prefetch, sampler, LoRA
  "r4d_model_bf16|"
  "r4d_prefetch|"
  "r4d_sample_chain_f32|"
  "r4d_sample_stages_f32|"
  "r4d_sample_ngram_f32|"
  "r4d_lora_bf16|"
  # Vision tower & Control Vectors
  "r4d_attn_dense_bf16|"
  "r4d_attn_vit_h72_bf16|"
  "r4d_vit_bf16|"
  "r4d_encoder_bf16|"
  "r4d_hc_bf16|"
)

set(R4D_SRC "")
foreach(u ${R4D_UNITS})
  string(REPLACE "|" ";" parts "${u}")
  list(GET parts 0 unit)
  list(LENGTH parts n)
  set(extra "")
  if(n GREATER 1)
    list(GET parts 1 extra)
  endif()
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "libr4d_hy4flash unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  if(extra)
    set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${extra}")
  endif()
  list(APPEND R4D_SRC "${src}")
endforeach()

set(R4D_DECLARATION r4d_rows.cpp r4d_layout.cpp r4d_fp8_layout.cpp r4d_iqr_layout.cpp r4d_shapes.cpp
                    r4d_fuse.cpp r4d_hsimd.cpp)
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/RadSimdLevels.cmake)
rad_simd_level_objects(r4d_hsimd ${CMAKE_CURRENT_SOURCE_DIR}/r4d_hsimd_kernels.cpp R4D_HSIMD_OBJS
                       DEFINE R4D_HSIMD_LEVEL INCLUDES ${CMAKE_CURRENT_SOURCE_DIR})
list(APPEND R4D_DECLARATION ${R4D_HSIMD_OBJS})

rad_add_plugin(libr4d_hy4flash kernels
  SOURCES     ${R4D_DECLARATION}
  HIP_SOURCES ${R4D_SRC}
  GPU_TARGETS ${R4D_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(libr4d_hy4flash PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)

add_executable(r4d_hy4flash_selftest ${CMAKE_CURRENT_SOURCE_DIR}/r4d_selftest.cpp)
target_link_libraries(r4d_hy4flash_selftest PRIVATE radiance::abi ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
target_include_directories(r4d_hy4flash_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(r4d_hy4flash_selftest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
install(TARGETS r4d_hy4flash_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

set_target_properties(libr4d_hy4flash PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

set(R4D_OVERRIDE_UNITS "" CACHE STRING
    "units of libr4d_hy4flash (as in R4D_UNITS, ';'-separated) to build as an override")
set(R4D_OVERRIDE_BASE "" CACHE FILEPATH
    "the libr4d_hy4flash.so the override is built over; empty for this tree's")
if(R4D_OVERRIDE_UNITS)
  set(R4D_UNIT_NAMES "")
  foreach(u ${R4D_UNITS})
    string(REGEX REPLACE "\\|.*$" "" unit "${u}")
    list(APPEND R4D_UNIT_NAMES ${unit})
  endforeach()
  set(R4D_OVERRIDE_SRC "")
  foreach(unit ${R4D_OVERRIDE_UNITS})
    string(REGEX REPLACE "\\.hip$" "" unit "${unit}")
    if(NOT unit IN_LIST R4D_UNIT_NAMES)
      message(FATAL_ERROR "R4D_OVERRIDE_UNITS names '${unit}', which is not a unit of libr4d_hy4flash")
    endif()
    list(APPEND R4D_OVERRIDE_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
  endforeach()
  set(R4D_OVERRIDE_OVER libr4d_hy4flash)
  if(R4D_OVERRIDE_BASE)
    set(R4D_OVERRIDE_OVER "${R4D_OVERRIDE_BASE}")
  endif()
  rad_add_kernel_override(libr4d_hy4flash_override BASE ${R4D_OVERRIDE_OVER}
    HIP_SOURCES ${R4D_OVERRIDE_SRC}
    GPU_TARGETS ${R4D_GPU_TARGETS}
    INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR}
    CUID_NAME   libr4d_hy4flash)
  set_target_properties(libr4d_hy4flash_override PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
endif()
