target_sources(core PRIVATE "${yyjson_SOURCE_DIR}/src/yyjson.c" input.cpp manifest.cpp output.cpp inspect.cpp)
add_library(vsim_json INTERFACE)
target_include_directories(vsim_json INTERFACE "${yyjson_SOURCE_DIR}/src")
target_link_libraries(core PRIVATE vsim_json)
set_target_properties(core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(physika_vsim_native SHARED python.cpp ../../solvers/deformable/delaunay.cpp ../../solvers/liquid/surface.cpp)
target_sources(physika_vsim_native PRIVATE ../../export/vdb.cpp ../../third_party/lz4.c)
target_sources(physika_vsim_native PRIVATE ../../solvers/liquid/wetness.cpp)
target_include_directories(physika_vsim_native PRIVATE ../../third_party)
target_link_libraries(physika_vsim_native PRIVATE core vsim_json)
set_target_properties(physika_vsim_native PROPERTIES PREFIX "" SUFFIX ".bin"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Keep the static C++ runtime and its locale facet IDs private to this library.
  set(exports "${CMAKE_CURRENT_BINARY_DIR}/vsim.map")
  file(CONFIGURE OUTPUT "${exports}" CONTENT "{ global: physika_*; local: *; };\n")
  # A weak reference alone won't pull the pure virtual handler from libstdc++.a.
  target_link_options(physika_vsim_native PRIVATE -static-libstdc++ -static-libgcc
    "LINKER:-u,__cxa_pure_virtual" "LINKER:--version-script=${exports}")
  set_property(TARGET physika_vsim_native APPEND PROPERTY LINK_DEPENDS "${exports}")
endif()

add_executable(test_vsim ../../tests/vsim.cpp)
target_link_libraries(test_vsim PRIVATE core)
add_test(NAME vsim COMMAND test_vsim)
set_target_properties(test_vsim PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
physika_checked_tests()
