cmake_minimum_required(VERSION 3.18)
project(qwenimage21_jni CXX)

# Prebuilt libMNN.so (scsonic/MNN branch qwen-image-21, built by scripts/build_libmnn_android.sh)
add_library(MNN SHARED IMPORTED)
set_target_properties(MNN PROPERTIES
    IMPORTED_LOCATION ${CMAKE_CURRENT_LIST_DIR}/../jniLibs/${ANDROID_ABI}/libMNN.so)

add_library(qwenimage21_jni SHARED
    qwenimage21_jni.cpp
    dit_cl/cl_loader.cpp
    dit_cl/ring_streamer.cpp
    dit_cl/dit_engine.cpp
    dit_cl/vk_loader.cpp
    dit_cl/vk_engine.cpp
    dit_cl/cpu_engine.cpp
    dit_cl/qnn_htp.cpp
    dit_cl/gemm_bench.cpp)

target_include_directories(qwenimage21_jni PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/include
    ${CMAKE_CURRENT_LIST_DIR}/include/QNN
    ${CMAKE_CURRENT_LIST_DIR}/dit_cl)

target_compile_options(qwenimage21_jni PRIVATE -O3 -std=c++17 -fexceptions)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(qwenimage21_jni PRIVATE -march=armv8.2-a+fp16)
endif()

target_link_libraries(qwenimage21_jni MNN dl log android)
