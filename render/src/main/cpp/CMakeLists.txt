cmake_minimum_required(VERSION 3.22)
project(spatialrender CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Compile the GLSL shaders with the NDK's glslc into C initialiser lists that
# renderer.cpp #includes, so the SPIR-V ships inside the .so.
find_program(GLSLC glslc REQUIRED HINTS
    "${ANDROID_NDK}/shader-tools/windows-x86_64"
    "${ANDROID_NDK}/shader-tools/linux-x86_64"
    "${ANDROID_NDK}/shader-tools/darwin-x86_64")
set(SHADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_OUT}")
set(SHADER_INCS)
foreach(shader splat.vert splat.frag splat_project.comp splat_scan.comp splat_compact.comp)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}")
    set(out "${SHADER_OUT}/${shader}.inc")
    add_custom_command(
        OUTPUT "${out}"
        COMMAND "${GLSLC}" -O --target-env=vulkan1.1 -mfmt=c -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                -o "${out}" "${src}"
        DEPENDS "${src}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common.glsl"
        COMMENT "glslc ${shader}")
    list(APPEND SHADER_INCS "${out}")
endforeach()

add_library(spatialrender SHARED renderer.cpp prune.cpp jni.cpp ${SHADER_INCS})
target_include_directories(spatialrender PRIVATE "${SHADER_OUT}")
target_compile_definitions(spatialrender PRIVATE VK_USE_PLATFORM_ANDROID_KHR)
target_compile_options(spatialrender PRIVATE -Wall -Wextra -O2)
target_link_libraries(spatialrender vulkan android log)
