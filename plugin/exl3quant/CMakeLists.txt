# plugins/exl3quant/CMakeLists.txt -- EXL3-V3 quantiser importer plugin (host only, ABI 46).

find_library(EXL3QUANT_LIBM m)
find_package(Threads REQUIRED)

rad_add_plugin(exl3quant quantizers
  SOURCES
    exl3_quant.cpp
    exl3_src.cpp
    $<TARGET_OBJECTS:exl3_import_c>
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_import_headers Threads::Threads
)
target_compile_options(exl3quant PRIVATE -ffp-contract=off)
if(EXL3QUANT_LIBM)
  target_link_libraries(exl3quant PRIVATE ${EXL3QUANT_LIBM})
endif()

if(RAD_BUILD_TESTS)
  add_executable(exl3quant_test
    tests/exl3quant_test.cpp
    $<TARGET_OBJECTS:exl3_import_c>
  )
  target_include_directories(exl3quant_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(exl3quant_test PRIVATE -ffp-contract=off)
  target_link_libraries(exl3quant_test PRIVATE exl3_import_headers Threads::Threads ${CMAKE_DL_LIBS})
  if(EXL3QUANT_LIBM)
    target_link_libraries(exl3quant_test PRIVATE ${EXL3QUANT_LIBM})
  endif()
  add_test(NAME exl3quant_test COMMAND exl3quant_test $<TARGET_FILE:exl3quant>)
  set_tests_properties(exl3quant_test PROPERTIES LABELS "host;unit;fast")
endif()
