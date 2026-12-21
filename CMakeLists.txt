cmake_minimum_required(VERSION 3.18)
project(PerDif VERSION 1.6.0 LANGUAGES C)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

option(PERDIF_BUILD_CLI "Build the two command-line programs" ON)
option(PERDIF_BUILD_EXAMPLES "Build the in-memory C example" ON)
option(PERDIF_BUILD_BENCHMARKS "Build benchmarks and the CLI comparison tools" OFF)

option(PERDIF_DISABLE_SIMD "Use portable simplex projection kernels" OFF)
option(PERDIF_TEST_YAHOO "Run the complete Yahoo regression in CTest" OFF)

include(cmake/PerDifCBLAS.cmake)
set(optimizer_sources src/optimization/fit.c src/optimization/projection.c src/optimization/hull.c)
if(PERDIF_DISABLE_SIMD)
  set_source_files_properties(src/optimization/projection.c tests/unit/projection.c PROPERTIES
    COMPILE_DEFINITIONS PERDIF_DISABLE_SIMD)
endif()
add_library(perdif src/sparse/model.c src/diffusion/propagate.c src/diffusion/walk.c src/diffusion/batch.c
    src/diffusion/tile.c ${optimizer_sources})
add_library(PerDif::perdif ALIAS perdif)
set_target_properties(perdif PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}
  C_VISIBILITY_PRESET hidden C_EXTENSIONS OFF)
target_compile_features(perdif PRIVATE c_std_11)
target_include_directories(perdif
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE src)
target_link_libraries(perdif PRIVATE PerDif::CBLAS m)

if(PERDIF_BUILD_CLI)
  find_package(Threads REQUIRED)
  add_library(perdif_cli STATIC cli/args.c cli/cache.c cli/input.c cli/output.c cli/run.c cli/tiles.c)
  target_compile_definitions(perdif_cli PRIVATE _POSIX_C_SOURCE=200809L
    $<$<PLATFORM_ID:Darwin>:_DARWIN_C_SOURCE>)
  target_compile_features(perdif_cli PUBLIC c_std_11)
  target_link_libraries(perdif_cli PUBLIC PerDif::perdif PRIVATE Threads::Threads)
  foreach(tool IN ITEMS learn mselect)
    add_executable(perdif_${tool} cli/${tool}.c)
    target_link_libraries(perdif_${tool} PRIVATE perdif_cli)
    if(APPLE)
      set_target_properties(perdif_${tool} PROPERTIES
        INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
    elseif(UNIX)
      set_target_properties(perdif_${tool} PROPERTIES
        INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
    endif()
    install(TARGETS perdif_${tool} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endforeach()
endif()

if(PERDIF_BUILD_EXAMPLES)
  add_executable(perdif_example examples/quickstart.c)
  target_compile_features(perdif_example PRIVATE c_std_11)
  target_link_libraries(perdif_example PRIVATE PerDif::perdif)
endif()

if(PERDIF_BUILD_BENCHMARKS)
  add_executable(perdif_benchmark benchmark/benchmark.c)
  target_compile_features(perdif_benchmark PRIVATE c_std_11)
  target_compile_definitions(perdif_benchmark PRIVATE _POSIX_C_SOURCE=200809L)
  target_link_libraries(perdif_benchmark PRIVATE PerDif::perdif m)
  # Use the private step kernel even when the library hides its symbols.
  add_executable(perdif_propagation benchmark/propagation.c src/diffusion/propagate.c)
  target_include_directories(perdif_propagation PRIVATE src)
  target_compile_features(perdif_propagation PRIVATE c_std_11)
  target_link_libraries(perdif_propagation PRIVATE PerDif::perdif m)
  if(PERDIF_BUILD_CLI)
    add_executable(perdif_compare benchmark/compare.c)
    target_include_directories(perdif_compare PRIVATE cli)
    target_compile_definitions(perdif_compare PRIVATE _POSIX_C_SOURCE=200809L
      $<$<PLATFORM_ID:Darwin>:_DARWIN_C_SOURCE>)
    target_link_libraries(perdif_compare PRIVATE perdif_cli PerDif::perdif m)

    # Use the private optimizer kernels even when the installed library hides them.
    add_executable(perdif_solvers benchmark/solvers/main.c benchmark/solvers/active.c
      src/optimization/hull.c src/optimization/projection.c)
    target_include_directories(perdif_solvers PRIVATE cli src)
    target_compile_definitions(perdif_solvers PRIVATE _POSIX_C_SOURCE=200809L
      $<$<PLATFORM_ID:Darwin>:_DARWIN_C_SOURCE>)
    target_link_libraries(perdif_solvers PRIVATE perdif_cli PerDif::perdif PerDif::CBLAS m)
  endif()
endif()

if(BUILD_TESTING)
  # Compile the private optimizer here to test it without exporting its symbols.
  add_executable(test_fit tests/unit/fit.c ${optimizer_sources})
  target_include_directories(test_fit PRIVATE include src)
  target_compile_features(test_fit PRIVATE c_std_11)
  target_link_libraries(test_fit PRIVATE PerDif::CBLAS m)
  add_test(NAME optimizer COMMAND test_fit)

  add_executable(test_projection tests/unit/projection.c src/optimization/projection.c)
  target_include_directories(test_projection PRIVATE include src)
  target_compile_features(test_projection PRIVATE c_std_11)
  target_link_libraries(test_projection PRIVATE m)
  add_test(NAME projection COMMAND test_projection)

  add_executable(test_hull tests/unit/hull.c src/optimization/hull.c)
  target_include_directories(test_hull PRIVATE src)
  add_executable(test_active tests/unit/active.c benchmark/solvers/active.c)
  target_include_directories(test_active PRIVATE benchmark/solvers)
  foreach(method IN ITEMS active hull)
    target_compile_features(test_${method} PRIVATE c_std_11)
    target_link_libraries(test_${method} PRIVATE m)
    add_test(NAME ${method} COMMAND test_${method})
  endforeach()

  add_executable(test_indices tests/unit/indices.c src/diffusion/propagate.c)
  target_include_directories(test_indices PRIVATE include src)
  target_compile_features(test_indices PRIVATE c_std_11)
  add_test(NAME indices COMMAND test_indices)

  add_executable(test_api tests/unit/api.c)
  target_compile_features(test_api PRIVATE c_std_11)
  target_link_libraries(test_api PRIVATE PerDif::perdif m)
  add_test(NAME public_api COMMAND test_api)
  if(TARGET perdif_benchmark)
    add_test(NAME propagation COMMAND perdif_propagation 128 8 3)
    add_test(NAME traversal COMMAND perdif_benchmark --traversal 128 8 17 3)
  endif()
  if(PERDIF_BUILD_EXAMPLES)
    add_test(NAME example COMMAND perdif_example)
  endif()
  if(PERDIF_BUILD_CLI)
    find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
    set(integration_tests cli cache hull_benchmark systems reuse kernels)
    if(TARGET perdif_solvers)
      list(APPEND integration_tests solvers)
    endif()
    if(PERDIF_TEST_YAHOO)
      list(APPEND integration_tests yahoo)
      if(TARGET perdif_compare)
        foreach(strategy IN ITEMS free dictionary)
          add_test(NAME compare_${strategy} COMMAND perdif_compare learn
            -input_dir=${CMAKE_CURRENT_SOURCE_DIR}/data/in/yahoo -strategy=${strategy} -max_walk=3)
        endforeach()
        add_test(NAME compare_validation COMMAND perdif_compare mselect
          -input_dir=${CMAKE_CURRENT_SOURCE_DIR}/data/in/yahoo -max_walk=10)
        add_test(NAME compare_projection COMMAND perdif_compare projection
          -input_dir=${CMAKE_CURRENT_SOURCE_DIR}/data/in/yahoo -strategy=dictionary -max_walk=3)
        add_test(NAME compare_hull COMMAND perdif_compare hull
          -input_dir=${CMAKE_CURRENT_SOURCE_DIR}/data/in/yahoo -strategy=dictionary -max_walk=3)
        add_test(NAME compare_traversal COMMAND perdif_compare traversal
          -input_dir=${CMAKE_CURRENT_SOURCE_DIR}/data/in/yahoo -strategy=dictionary -max_walk=3
          -solver=hull -traversal=auto)
        add_test(NAME compare_reuse COMMAND perdif_compare reuse
          -input_dir=${CMAKE_CURRENT_SOURCE_DIR}/data/in/yahoo -strategy=dictionary -max_walk=3
          -solver=hull -traversal=auto)
        add_test(NAME compare_tiles COMMAND perdif_compare reuse
          -input_dir=${CMAKE_CURRENT_SOURCE_DIR}/data/in/yahoo -strategy=dictionary -max_walk=3
          -solver=hull -traversal=auto -reuse_tiles=8)
        add_test(NAME solver_study COMMAND perdif_solvers
          -input_dir=${CMAKE_CURRENT_SOURCE_DIR}/data/in/yahoo -strategy=dictionary -max_walk=3)
        set_tests_properties(compare_free compare_dictionary compare_validation
          compare_projection compare_hull compare_traversal compare_reuse compare_tiles solver_study
          PROPERTIES
          ENVIRONMENT "OPENBLAS_NUM_THREADS=1;VECLIB_MAXIMUM_THREADS=1")
      endif()
    endif()
    foreach(suite IN LISTS integration_tests)
      add_test(NAME ${suite} COMMAND ${CMAKE_COMMAND} -E env
        "PERDIF_BIN_DIR=$<TARGET_FILE_DIR:perdif_learn>" "OPENBLAS_NUM_THREADS=1"
        "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_${suite}.py")
    endforeach()
  endif()
endif()

install(TARGETS perdif EXPORT PerDifTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES include/perdif/perdif.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/perdif)
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/PerDif)

set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/PerDif")
set(PERDIF_STATIC ON)
if(BUILD_SHARED_LIBS)
  set(PERDIF_STATIC OFF)
endif()
configure_package_config_file(cmake/PerDifConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/PerDifConfig.cmake" INSTALL_DESTINATION "${config_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/PerDifConfigVersion.cmake"
  COMPATIBILITY SameMajorVersion)
install(EXPORT PerDifTargets NAMESPACE PerDif:: DESTINATION "${config_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/PerDifConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/PerDifConfigVersion.cmake"
              cmake/PerDifCBLAS.cmake DESTINATION "${config_dir}")
