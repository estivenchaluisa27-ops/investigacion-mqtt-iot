idf_component_register(
    SRCS "inference.cc" "model_data.c" "main.c" "features.c"
    INCLUDE_DIRS "."
)

if("$ENV{MQTTSTF_CALIB}" STREQUAL "1")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE APP_TFLM_CALIB=1)
endif()
