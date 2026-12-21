# A downstream project. Configure only against the installed package.
cmake_minimum_required(VERSION 3.18)
project(PerDifConsumer LANGUAGES C)
find_package(PerDif 1.7 CONFIG REQUIRED)
add_executable(consumer ../../examples/quickstart.c)
target_compile_features(consumer PRIVATE c_std_11)
target_link_libraries(consumer PRIVATE PerDif::perdif)
enable_testing()
add_test(NAME installed_api COMMAND consumer)
set_tests_properties(installed_api PROPERTIES
  PASS_REGULAR_EXPRESSION "Unseen items: 2 [(]0.50[)], 3 [(]0.00[)]")

# Exercise the public solver, traversal and paired batch APIs through the installed header and target.
add_executable(consumer_api ../unit/api.c)
target_compile_features(consumer_api PRIVATE c_std_11)
target_link_libraries(consumer_api PRIVATE PerDif::perdif m)
add_test(NAME installed_solver_api COMMAND consumer_api)
