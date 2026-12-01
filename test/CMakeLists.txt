add_executable(conv2d_test conv2d_test.cpp)
target_link_libraries(conv2d_test PRIVATE mnist_core)
add_test(NAME conv2d COMMAND conv2d_test)

find_program(NODE_EXECUTABLE NAMES node nodejs)
if(NODE_EXECUTABLE)
    add_test(
        NAME cli_web_inference
        COMMAND "${NODE_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/inference_test.js"
                "$<TARGET_FILE:mnist_cpp>" "${PROJECT_SOURCE_DIR}/docs"
    )
else()
    message(STATUS "Node.js unavailable, skipping the CLI and web inference regression test")
endif()
