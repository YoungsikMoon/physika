# SPDX-License-Identifier: MIT OR Apache-2.0
cmake_minimum_required(VERSION 3.21)
project(physika_cloth LANGUAGES C CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
if(WIN32)
  add_compile_definitions(_USE_MATH_DEFINES) # or Microsoft's headers keep M_PI to themselves
endif()
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
option(CLOTH_HERE "for this machine's processor only" OFF)
if(CLOTH_HERE)
  set(processor -march=native)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set(processor -march=x86-64-v3)
endif()
# Compiled once, so that the library and the tool agree to the last bit.
add_library(solver OBJECT src/solver.cpp)
set_target_properties(solver PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(solver PUBLIC Threads::Threads)
target_compile_options(solver PUBLIC ${processor} -fopenmp-simd) # the marked loops in one go, no OpenMP library
# A card does it many times faster, so a library without its kernels isn't made by accident.
option(CLOTH_PROCESSOR_ONLY "without the kernels for cards, to compare with" OFF)
if(NOT CLOTH_PROCESSOR_ONLY AND NOT APPLE)
  set(kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/card)
  add_executable(ptx src/card/ptx.cpp)
  target_link_libraries(ptx PRIVATE ${CMAKE_DL_LIBS})
  # Machine code for these, by compute capability: GTX 16 and RTX 20, RTX 30, RTX 40. On any other card the driver compiles the
  # PTX at the first start, within a minute. Each takes a minute here: -DCLOTH_KINDS=89 while working on kernels. nvrtc 11.8
  # doesn't know RTX 50.
  if(NOT CLOTH_KINDS)
    set(CLOTH_KINDS 75 86 89) # not kept in the build folder
  endif()
  include(tools/nvrtc.cmake)
  set(hair ${CMAKE_CURRENT_SOURCE_DIR}/src/hair)
  set(cloth_from ${kernels}/kernels.cu ${kernels}/layout.h ${kernels}/step.inc)
  set(hair_from ${hair}/hair.cu ${hair}/strand.h ${hair}/stages.h)
  set(cloth_in ${kernels})
  set(hair_in ${hair})
  set(made)
  foreach(what cloth hair)
    add_custom_command(OUTPUT ${what}_kernels.cpp
      COMMAND ptx ${nvrtc} ${${what}_in} ${CMAKE_CURRENT_BINARY_DIR}/${what}_kernels.cpp ${what} ${CLOTH_KINDS}
      DEPENDS ptx ${${what}_from} VERBATIM)
    list(APPEND made ${what}_kernels.cpp)
    foreach(kind ${CLOTH_KINDS})
      add_custom_command(OUTPUT ${what}_${kind}.cpp
        COMMAND ptx ${nvrtc} ${${what}_in} ${CMAKE_CURRENT_BINARY_DIR}/${what}_${kind}.cpp ${what} sm_${kind}
        DEPENDS ptx ${${what}_from} VERBATIM)
      list(APPEND made ${what}_${kind}.cpp)
    endforeach()
  endforeach()
  # For a test alone: a card library that asks every max, min, force and limit whether it is a number.
  add_custom_command(OUTPUT asked.cpp
    COMMAND ptx ${nvrtc} ${kernels} ${CMAKE_CURRENT_BINARY_DIR}/asked.cpp cloth -DASKED
    DEPENDS ptx ${cloth_from})
  add_library(asked STATIC EXCLUDE_FROM_ALL src/solver.cpp src/api.cpp asked.cpp)
  target_compile_definitions(asked PUBLIC CARD ASKED)
  target_include_directories(asked PUBLIC include PRIVATE src/card)
  target_link_libraries(asked PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
  target_compile_options(asked PUBLIC ${processor} -fopenmp-simd)
endif()
# On a Mac its graphics. Only building needs Xcode with the Metal toolchain.
if(APPLE AND NOT CLOTH_PROCESSOR_ONLY)
  enable_language(OBJCXX)
  set(kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/card)
  add_custom_command(OUTPUT metal.cpp
    COMMAND xcrun metal -std=metal3.0 -mmacosx-version-min=13.0 -fno-fast-math -Wno-c++17-extensions -Wno-unused-value -Wno-unused-variable ${kernels}/kernels.metal -o kernels.metallib
    COMMAND ${CMAKE_COMMAND} -DIN=kernels.metallib -DOUT=metal.cpp -P ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed.cmake
    DEPENDS ${kernels}/kernels.metal ${kernels}/metal.h ${kernels}/kernels.cu ${kernels}/layout.h tools/embed.cmake)
  target_sources(solver PRIVATE metal.cpp src/card/apple.mm)
  set_source_files_properties(src/card/apple.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  target_compile_definitions(solver PUBLIC CARD)
  target_link_libraries(solver PUBLIC "-framework Metal" "-framework Foundation")
elseif(NOT CLOTH_PROCESSOR_ONLY)
  target_sources(solver PRIVATE ${made})
  target_include_directories(solver PRIVATE src/card)
  target_compile_definitions(solver PUBLIC CARD)
  target_link_libraries(solver PUBLIC ${CMAKE_DL_LIBS})
endif()
add_library(physika_cloth SHARED src/api.cpp src/hair/hair.cpp)
target_compile_options(physika_cloth PRIVATE ${processor} -fopenmp-simd -fno-math-errno)
target_include_directories(physika_cloth PUBLIC include)
target_link_libraries(physika_cloth PRIVATE solver)
add_executable(bake tools/bake.cpp)
target_link_libraries(bake PRIVATE solver)
enable_testing()
set(cores ${CMAKE_CURRENT_SOURCE_DIR}/../blender/cores.py) # each test on a few cores, or every one would take all of them
if(NOT CMAKE_SYSTEM_NAME STREQUAL Linux OR NOT EXISTS ${cores})
  set(cores)
endif()
foreach(t apart bend cut fold hair levels near shell solid step)
  add_executable(${t} tests/${t}.cpp)
  target_link_libraries(${t} PRIVATE Threads::Threads)
  add_test(NAME ${t} COMMAND ${cores} $<TARGET_FILE:${t}>)
endforeach()
add_executable(nowhere tests/nowhere.cpp) # from outside, but not through the library's interface: the solver as it is, card and all
target_link_libraries(nowhere PRIVATE solver)
add_test(NAME nowhere COMMAND ${cores} $<TARGET_FILE:nowhere>)
if(TARGET asked AND NOT WIN32)
  add_executable(numbers tests/card.c)
  target_link_libraries(numbers PRIVATE asked m)
  add_test(NAME numbers COMMAND ${cores} $<TARGET_FILE:numbers>)
  add_executable(first tests/first.c) # that library has PTX alone
  target_link_libraries(first PRIVATE asked)
  add_test(NAME first COMMAND ${cores} $<TARGET_FILE:first>)
  add_executable(bakeAsked EXCLUDE_FROM_ALL tools/bake.cpp) # the same question over any scene
  target_link_libraries(bakeAsked PRIVATE asked)
endif()
foreach(file api.c card.c impossible.c crowd.c net.c out.c groom.c scarce.c which.cpp)
  get_filename_component(t ${file} NAME_WE)
  add_executable(${t} tests/${file})
  target_link_libraries(${t} PRIVATE physika_cloth $<$<NOT:$<PLATFORM_ID:Windows>>:m>)
  add_test(NAME ${t} COMMAND ${cores} $<TARGET_FILE:${t}>)
endforeach()
if(APPLE)
  add_executable(apple tests/apple.mm)
  target_link_libraries(apple PRIVATE physika_cloth "-framework Metal" "-framework Foundation")
  add_test(NAME apple COMMAND apple)
endif()
