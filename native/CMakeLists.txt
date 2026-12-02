cmake_minimum_required(VERSION 3.16)
project(geothink LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

add_library(geothink SHARED
    src/abi.cpp
    src/utf8.cpp
    src/qmatrix.cpp
    src/dina.cpp
    src/acdm.cpp
    src/mixer.cpp
    src/score_official.cpp
    src/evidence_assemble.cpp
    src/tool_validate.cpp
)

target_include_directories(geothink
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

set_target_properties(geothink PROPERTIES
    OUTPUT_NAME "geothink"
    VERSION 1.0.0
    SOVERSION 1
)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(geothink PRIVATE -Wall -Wextra -fPIC)
endif()
