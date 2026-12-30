/* Inferencia TFLM INT8 para AE-MQTT (12 -> 32 -> 16 -> 8 -> 16 -> 32 -> 12). */
#include "inference.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "esp_log.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "model_data.h"

static const char *TAG = "tflm";

#define TENSOR_ARENA_SIZE 8192
#define AE_DIM 12

/* Mismos valores que models/AE_MQTT_scaler.json (split agrupado, semilla 42). */
static const float kMean[AE_DIM] = {
    5.177673556464944f, 2.342037114304054e-05f, 197.57719379966375f,
    397.9447969877157f, 7.21271528047777f, 1.0f,
    4.631026525903086f, 1.9862937795205258f, 0.0f,
    0.0f, 1.3544693798367065f, 0.7323385922285357f
};
static const float kStd[AE_DIM] = {
    0.2667708684865579f, 0.005182732872314629f, 9.715595697093486f,
    7.558961847090302f, 0.04568654955886176f, 1.0f,
    1.4036625276348835f, 0.1432624168359507f, 1.0f,
    1.0f, 0.03270058894871798f, 0.04381717193994916f
};

/* Cuantizacion del modelo INT8 (out/int8_compare.json). */
static const float kInputScale = 0.0315958634018898f;
static const int32_t kInputZeroPoint = -3;
static const float kOutputScale = 0.031735360622406006f;
static const int32_t kOutputZeroPoint = -6;

static uint8_t s_arena[TENSOR_ARENA_SIZE] __attribute__((aligned(16)));
static tflite::MicroMutableOpResolver<1> s_resolver;
static tflite::MicroInterpreter *s_interp = nullptr;

int infer_init(void)
{
    if (s_interp != nullptr) {
        return 0;
    }
    tflite::InitializeTarget();
    const tflite::Model *model = tflite::GetModel(g_ae_mqtt_int8_tflite);
    if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "modelo TFLM invalido o version incompatible");
        return -1;
    }
    if (s_resolver.AddFullyConnected() != kTfLiteOk) {
        ESP_LOGE(TAG, "no se pudo registrar FULLY_CONNECTED");
        return -2;
    }
    s_interp = new tflite::MicroInterpreter(model, s_resolver, s_arena, TENSOR_ARENA_SIZE);
    if (s_interp == nullptr) {
        return -3;
    }
    if (s_interp->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors fallo (arena=%d B)", TENSOR_ARENA_SIZE);
        return -4;
    }
    ESP_LOGI(TAG, "TFLM listo: arena_usada=%u B de %u B",
             (unsigned)s_interp->arena_used_bytes(), (unsigned)TENSOR_ARENA_SIZE);
    return 0;
}

int infer_arena_used_bytes(void)
{
    return s_interp ? (int)s_interp->arena_used_bytes() : -1;
}

int infer_score_scaled(const float *x_scaled, float *score)
{
    if (s_interp == nullptr || x_scaled == nullptr || score == nullptr) {
        return -1;
    }
    TfLiteTensor *input = s_interp->input(0);
    TfLiteTensor *output = s_interp->output(0);
    if (input == nullptr || output == nullptr) {
        return -2;
    }
    for (int i = 0; i < AE_DIM; i++) {
        float q = roundf(x_scaled[i] / kInputScale) + (float)kInputZeroPoint;
        if (q < -128.0f) q = -128.0f;
        if (q > 127.0f) q = 127.0f;
        input->data.int8[i] = (int8_t)q;
    }
    if (s_interp->Invoke() != kTfLiteOk) {
        return -3;
    }
    float err = 0.0f;
    for (int i = 0; i < AE_DIM; i++) {
        float recon = ((float)output->data.int8[i] - (float)kOutputZeroPoint) * kOutputScale;
        float d = x_scaled[i] - recon;
        err += d * d;
    }
    *score = err / (float)AE_DIM;
    return 0;
}

int infer_score_raw(const float *x_raw, float *score)
{
    if (x_raw == nullptr) {
        return -1;
    }
    float x_scaled[AE_DIM];
    for (int i = 0; i < AE_DIM; i++) {
        float s = kStd[i] < 1e-8f ? 1.0f : kStd[i];
        x_scaled[i] = (x_raw[i] - kMean[i]) / s;
    }
    return infer_score_scaled(x_scaled, score);
}
