idf_component_register(
    SRCS "inference.cc" "model_data.c" "main.c" "features.c"
    INCLUDE_DIRS "."
)

if("$ENV{MQTTSTF_LAB}" STREQUAL "1")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE APP_TFLM_LAB=1)
endif()
