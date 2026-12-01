# plugin/exl3i/CMakeLists.txt -- gfx12 kernel library and host tests for EXL3-V3.

find_library(EXL3I_LIBM m)
find_library(EXL3I_DL dl)

set(EXL3I_C_FLAGS -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)

# Host embedding gather objects exposed internally so embed parity tests do not reach across
# plugin directories with relative paths.
add_library(exl3_embed_host OBJECT
  embed_exl3i.cpp
  embed_tq.cpp
)
set_target_properties(exl3_embed_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(exl3_embed_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(exl3_embed_host PRIVATE -ffp-contract=off)
target_link_libraries(exl3_embed_host PUBLIC exl3_import_headers)

if(RAD_BUILD_TESTS)
  add_executable(exl3i_plan_test
    tests/exl3i_plan_test.c
    $<TARGET_OBJECTS:exl3_import_c>
  )
  target_include_directories(exl3i_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(exl3i_plan_test PRIVATE -ffp-contract=off)
  target_link_libraries(exl3i_plan_test PRIVATE exl3_import_headers)
  if(EXL3I_LIBM)
    target_link_libraries(exl3i_plan_test PRIVATE ${EXL3I_LIBM})
  endif()
  add_test(NAME exl3i_plan_test COMMAND exl3i_plan_test)
  set_tests_properties(exl3i_plan_test PROPERTIES LABELS "host;unit;fast")

  add_executable(exl3i_plan_tab_test tests/exl3i_plan_tab_test.cpp)
  target_include_directories(exl3i_plan_tab_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(exl3i_plan_tab_test PRIVATE exl3_import_headers)
  add_test(NAME exl3i_plan_tab_test COMMAND exl3i_plan_tab_test)
  set_tests_properties(exl3i_plan_tab_test PROPERTIES LABELS "host;unit;fast")

  add_executable(exl3i_slot_test tests/exl3i_slot_test.cpp)
  target_include_directories(exl3i_slot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME exl3i_slot_test COMMAND exl3i_slot_test)
  set_tests_properties(exl3i_slot_test PROPERTIES LABELS "host;unit;fast")

  add_executable(exl3i_twopass_host_test
    tests/exl3i_twopass_host_test.c
    tests/exl3i_twopass_ref.c
    nt.c rows.c rerank.c pin.c moe.c moe_ref.c
    $<TARGET_OBJECTS:exl3_embed_host>
    $<TARGET_OBJECTS:exl3_import_c>
  )
  target_include_directories(exl3i_twopass_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
  )
  target_compile_definitions(exl3i_twopass_host_test PRIVATE EXL3I_NO_LIBR4D)
  target_compile_options(exl3i_twopass_host_test PRIVATE -ffp-contract=off)
  target_link_libraries(exl3i_twopass_host_test PRIVATE exl3_import_headers)
  if(EXL3I_LIBM)
    target_link_libraries(exl3i_twopass_host_test PRIVATE ${EXL3I_LIBM})
  endif()
  add_test(NAME exl3i_twopass_host_test COMMAND exl3i_twopass_host_test)
  set_tests_properties(exl3i_twopass_host_test PROPERTIES LABELS "host;unit;fast")

  add_executable(exl3i_rerank_host_test
    tests/exl3i_rerank_host_test.c
    rerank_ref.c
    $<TARGET_OBJECTS:exl3_import_c>
  )
  target_include_directories(exl3i_rerank_host_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(exl3i_rerank_host_test PRIVATE -ffp-contract=off)
  target_link_libraries(exl3i_rerank_host_test PRIVATE exl3_import_headers)
  if(EXL3I_LIBM)
    target_link_libraries(exl3i_rerank_host_test PRIVATE ${EXL3I_LIBM})
  endif()
  add_test(NAME exl3i_rerank_host_test COMMAND exl3i_rerank_host_test)
  set_tests_properties(exl3i_rerank_host_test PROPERTIES LABELS "host;unit;fast")

  add_executable(embed_exl3i_test
    tests/embed_exl3i_test.cpp
    embed_exl3i.cpp
    $<TARGET_OBJECTS:exl3_import_c>
  )
  target_include_directories(embed_exl3i_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(embed_exl3i_test PRIVATE -ffp-contract=off)
  target_link_libraries(embed_exl3i_test PRIVATE exl3_import_headers)
  if(EXL3I_LIBM)
    target_link_libraries(embed_exl3i_test PRIVATE ${EXL3I_LIBM})
  endif()
  add_test(NAME embed_exl3i_test COMMAND embed_exl3i_test)
  set_tests_properties(embed_exl3i_test PROPERTIES LABELS "host;unit;fast")

  add_executable(exl3i_moe_host_test
    tests/exl3i_moe_host_test.cpp
    moe_ref.c
    $<TARGET_OBJECTS:exl3_import_c>
  )
  target_include_directories(exl3i_moe_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
  )
  target_compile_options(exl3i_moe_host_test PRIVATE -ffp-contract=off)
  target_link_libraries(exl3i_moe_host_test PRIVATE exl3_import_headers)
  if(EXL3I_LIBM)
    target_link_libraries(exl3i_moe_host_test PRIVATE ${EXL3I_LIBM})
  endif()
  add_test(NAME exl3i_moe_host_test COMMAND exl3i_moe_host_test)
  set_tests_properties(exl3i_moe_host_test PROPERTIES LABELS "host")

  add_executable(exl3i_moe_schema_test tests/exl3i_moe_schema_test.cpp)
  target_include_directories(exl3i_moe_schema_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(exl3i_moe_schema_test PRIVATE exl3_import_headers)
  add_test(NAME exl3i_moe_schema_test COMMAND exl3i_moe_schema_test)
  set_tests_properties(exl3i_moe_schema_test PROPERTIES LABELS "host;unit;fast")
endif()

set(EXL3I_TARGETS "")
if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(EXL3I_TARGETS "^gfx12")
  if(NOT EXL3I_TARGETS)
    message(STATUS "exl3i: RDNA4 (gfx12xx) only -- skipping exl3i.so (RAD_GPU_TARGETS=${RAD_GPU_TARGETS})")
  endif()
endif()

if(RAD_HIP_FOUND AND EXL3I_TARGETS)
  rad_add_plugin(exl3i kernels
    SOURCES
      rows.c nt.c rerank.c pin.c moe.c moe_ref.c
      $<TARGET_OBJECTS:exl3_embed_host>
      $<TARGET_OBJECTS:exl3_import_c>
    HIP_SOURCES
      exl3i_nt_mad_int.hip
      exl3i_nt_mad_frac.hip
      exl3i_moe_mad_int.hip
      exl3i_moe_mad_frac.hip
      exl3i_moe_mad_fused_nw2.hip
      exl3i_moe_mad_fused_nw3.hip
      exl3i_a8_prep.hip
      exl3i_a8_gemm.hip
      exl3i_rerank.hip
      embed_exl3i.hip
      embed_tq.hip
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    LIBS exl3_import_headers
    GPU_TARGETS ${EXL3I_TARGETS}
  )
  set_target_properties(exl3i PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
  target_compile_options(exl3i PRIVATE $<$<COMPILE_LANGUAGE:C>:${EXL3I_C_FLAGS}>)
  option(EXL3I_ALIGN_PAGE "Start every exl3i device function on a 4 KB boundary" ON)
  if(EXL3I_ALIGN_PAGE)
    target_compile_options(exl3i PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-falign-functions=4096>)
  endif()
  string(REPLACE ";" " " _exl3i_bt "${EXL3I_TARGETS}")
  set(EXL3I_BUILD_ID "" CACHE STRING "Build id reported by rad_plugin_info")
  set(_exl3i_id "${EXL3I_BUILD_ID}")
  if(NOT _exl3i_id)
    execute_process(COMMAND git -C ${CMAKE_SOURCE_DIR} describe --always --dirty=+dirty --abbrev=12
                    OUTPUT_VARIABLE _exl3i_id OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  if(NOT _exl3i_id)
    set(_exl3i_id "nogit")
  endif()
  target_compile_definitions(exl3i PRIVATE
    "EXL3I_BUILD_TARGET=\"${_exl3i_bt}\""
    "EXL3I_BUILD_ID=\"${_exl3i_id}\""
  )
  if(EXL3I_LIBM)
    target_link_libraries(exl3i PRIVATE ${EXL3I_LIBM})
  endif()
endif()

if(RAD_HIP_FOUND AND EXL3I_TARGETS AND RAD_BUILD_TESTS)
  add_executable(exl3i_gpu_test tests/exl3i_gpu_test.hip pin.c $<TARGET_OBJECTS:exl3_import_c>)
  set_source_files_properties(tests/exl3i_gpu_test.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(exl3i_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(test_twopass tests/test_twopass.hip tests/exl3i_twopass_ref.c pin.c $<TARGET_OBJECTS:exl3_import_c>)
  set_source_files_properties(tests/test_twopass.hip PROPERTIES LANGUAGE HIP)
  set_source_files_properties(tests/exl3i_twopass_ref.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  target_include_directories(test_twopass PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests)

  add_executable(test_ks tests/test_ks.hip pin.c $<TARGET_OBJECTS:exl3_import_c>)
  set_source_files_properties(tests/test_ks.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(test_ks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(test_r16 tests/test_r16.hip $<TARGET_OBJECTS:exl3_import_c>)
  set_source_files_properties(tests/test_r16.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(test_r16 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(test_aq tests/test_aq.hip tests/exl3i_twopass_ref.c $<TARGET_OBJECTS:exl3_import_c>)
  set_source_files_properties(tests/test_aq.hip PROPERTIES LANGUAGE HIP)
  set_source_files_properties(tests/exl3i_twopass_ref.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  target_include_directories(test_aq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests)

  add_executable(test_rerank tests/test_rerank.hip rerank_ref.c $<TARGET_OBJECTS:exl3_import_c>)
  set_source_files_properties(tests/test_rerank.hip PROPERTIES LANGUAGE HIP)
  set_source_files_properties(rerank_ref.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  target_include_directories(test_rerank PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(test_moe tests/test_moe.hip moe_ref.c $<TARGET_OBJECTS:exl3_import_c>)
  set_source_files_properties(tests/test_moe.hip PROPERTIES LANGUAGE HIP)
  set_source_files_properties(moe_ref.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  target_include_directories(test_moe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests)

  add_executable(bench_twopass tests/bench_twopass.hip exl3i_a8_prep.hip exl3i_a8_gemm.hip pin.c)
  set_source_files_properties(tests/bench_twopass.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(bench_twopass PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(embed_exl3i_gpu_test
    tests/embed_exl3i_gpu_test.hip
    embed_exl3i.hip embed_tq.hip
    $<TARGET_OBJECTS:exl3_embed_host>
    $<TARGET_OBJECTS:exl3_import_c>
  )
  set_source_files_properties(tests/embed_exl3i_gpu_test.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(embed_exl3i_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  foreach(t exl3i_gpu_test test_twopass test_ks test_r16 test_aq test_rerank test_moe bench_twopass embed_exl3i_gpu_test)
    target_link_libraries(${t} PRIVATE exl3_import_headers)
    if(EXL3I_DL)
      target_link_libraries(${t} PRIVATE ${EXL3I_DL})
    endif()
    if(EXL3I_LIBM)
      target_link_libraries(${t} PRIVATE ${EXL3I_LIBM})
    endif()
    rad_hipify(${t} ${EXL3I_TARGETS})
  endforeach()

  add_test(NAME exl3i_gpu_test COMMAND exl3i_gpu_test $<TARGET_FILE:exl3i>)
  set_tests_properties(exl3i_gpu_test PROPERTIES LABELS "gpu" RESOURCE_LOCK card)
  add_test(NAME exl3i_twopass COMMAND test_twopass $<TARGET_FILE:exl3i>)
  set_tests_properties(exl3i_twopass PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 600)
  add_test(NAME exl3i_twopass_nofuse COMMAND test_twopass $<TARGET_FILE:exl3i> --nofuse)
  set_tests_properties(exl3i_twopass_nofuse PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 600)
  add_test(NAME exl3i_ks COMMAND test_ks $<TARGET_FILE:exl3i>)
  set_tests_properties(exl3i_ks PROPERTIES LABELS "gpu" RESOURCE_LOCK card)
  add_test(NAME exl3i_r16 COMMAND test_r16 $<TARGET_FILE:exl3i>)
  set_tests_properties(exl3i_r16 PROPERTIES LABELS "gpu" RESOURCE_LOCK card)
  add_test(NAME exl3i_aq COMMAND test_aq $<TARGET_FILE:exl3i>)
  set_tests_properties(exl3i_aq PROPERTIES LABELS "gpu" RESOURCE_LOCK card)
  add_test(NAME exl3i_rerank COMMAND test_rerank $<TARGET_FILE:exl3i> --quick)
  set_tests_properties(exl3i_rerank PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 900)
  add_test(NAME exl3i_moe COMMAND test_moe $<TARGET_FILE:exl3i>)
  set_tests_properties(exl3i_moe PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 900)
  add_test(NAME embed_exl3i_gpu_test COMMAND embed_exl3i_gpu_test)
  set_tests_properties(embed_exl3i_gpu_test PROPERTIES LABELS "gpu" RESOURCE_LOCK card)
endif()
