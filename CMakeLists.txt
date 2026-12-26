cmake_minimum_required(VERSION 3.16)
project(hybrid_ann_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(bench_hybrid src/bench_hybrid.cpp)
target_include_directories(bench_hybrid PRIVATE include third_party/hnswlib)
target_compile_options(bench_hybrid PRIVATE -O3 -march=native -mavx2 -mfma -funroll-loops -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(bench_hybrid PRIVATE OpenMP::OpenMP_CXX)

add_executable(bench_hybrid_v2 src/bench_hybrid_v2.cpp)
target_include_directories(bench_hybrid_v2 PRIVATE include)
target_compile_options(bench_hybrid_v2 PRIVATE -O3 -march=native -mavx2 -mfma -funroll-loops -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(bench_hybrid_v2 PRIVATE OpenMP::OpenMP_CXX)


add_executable(bench_hybrid_v3 src/bench_hybrid_v3.cpp)
target_include_directories(bench_hybrid_v3 PRIVATE include)
target_compile_options(bench_hybrid_v3 PRIVATE -O3 -march=native -mavx2 -mfma -funroll-loops -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(bench_hybrid_v3 PRIVATE OpenMP::OpenMP_CXX)


add_executable(bench_hybrid_v3_mt src/bench_hybrid_v3_mt.cpp)
target_include_directories(bench_hybrid_v3_mt PRIVATE include)
target_compile_options(bench_hybrid_v3_mt PRIVATE -O3 -march=native -mavx2 -mfma -funroll-loops -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(bench_hybrid_v3_mt PRIVATE OpenMP::OpenMP_CXX)


add_executable(bench_hybrid_v4_mt src/bench_hybrid_v4_mt.cpp)
target_include_directories(bench_hybrid_v4_mt PRIVATE include)
target_compile_options(bench_hybrid_v4_mt PRIVATE -O3 -march=native -mavx2 -mfma -funroll-loops -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(bench_hybrid_v4_mt PRIVATE OpenMP::OpenMP_CXX)


add_executable(bench_hybrid_v5_mt src/bench_hybrid_v5_mt.cpp)
target_include_directories(bench_hybrid_v5_mt PRIVATE include)
target_compile_options(bench_hybrid_v5_mt PRIVATE -O3 -march=native -mavx2 -mfma -funroll-loops -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(bench_hybrid_v5_mt PRIVATE OpenMP::OpenMP_CXX)

