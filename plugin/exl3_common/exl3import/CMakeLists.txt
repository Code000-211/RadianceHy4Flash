# plugin/exl3_common/exl3import/CMakeLists.txt -- shared EXL3-V3 wire format, schemas and C99 decoder.

add_library(exl3_import_headers INTERFACE)
target_include_directories(exl3_import_headers INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/common
)
target_link_libraries(exl3_import_headers INTERFACE radiance::abi)

# Bit-exact C99 decoder objects: -ffp-contract=off is required everywhere (plugins and tests)
# so FMA contraction never shifts the Hadamard decode off the reference oracle.
add_library(exl3_import_c OBJECT
  ${CMAKE_CURRENT_SOURCE_DIR}/common/exl3_decode.c
  ${CMAKE_CURRENT_SOURCE_DIR}/common/exl3i_decode.c
)
set_target_properties(exl3_import_c PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  C_STANDARD 99
  C_STANDARD_REQUIRED ON
)
target_compile_options(exl3_import_c PRIVATE -ffp-contract=off -Wall -Wextra)
target_link_libraries(exl3_import_c PUBLIC exl3_import_headers)
