/* Inferencia TFLM AE12 (12 -> 32 -> 16 -> 8 -> 16 -> 32 -> 12), FP32 o INT8.
 * Score = MSE(x_scaled, recon). Configuracion en model_config.h generado. */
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
#include "model_config.h"

static const char *TAG = "tflm";

#define TENSOR_ARENA_SIZE 32768
#define AE_DIM 12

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
    if (s_interp->inputs_size() != 1 || s_interp->outputs_size() != 1) {
        ESP_LOGE(TAG, "AE12 requiere 1 entrada y 1 salida (in=%d out=%d)",
                 (int)s_interp->inputs_size(), (int)s_interp->outputs_size());
        return -5;
    }
    TfLiteTensor *inp = s_interp->input(0);
    TfLiteTensor *out = s_interp->output(0);
    int last_in = inp->dims->data[inp->dims->size - 1];
    int last_out = out->dims->data[out->dims->size - 1];
    if (last_in != AE_DIM || last_out != AE_DIM) {
        ESP_LOGE(TAG, "shapes AE12 inesperados: in=%d out=%d", last_in, last_out);
        return -6;
    }
    ESP_LOGI(TAG, "TFLM AE12 listo: model=%s int8=%d arena_usada=%u B de %u B",
             MODEL_NAME, MODEL_IS_INT8, (unsigned)s_interp->arena_used_bytes(),
             (unsigned)TENSOR_ARENA_SIZE);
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
    if (input == nullptr) {
        return -2;
    }
#if MODEL_IS_INT8
    for (int i = 0; i < AE_DIM; i++) {
        float q = roundf(x_scaled[i] / MODEL_IN_SCALE) + (float)MODEL_IN_ZP;
        if (q < -128.0f) q = -128.0f;
        if (q > 127.0f) q = 127.0f;
        input->data.int8[i] = (int8_t)q;
    }
#else
    for (int i = 0; i < AE_DIM; i++) {
        input->data.f[i] = x_scaled[i];
    }
#endif
    if (s_interp->Invoke() != kTfLiteOk) {
        return -3;
    }
    TfLiteTensor *out = s_interp->output(0);
    float err = 0.0f;
    for (int i = 0; i < AE_DIM; i++) {
#if MODEL_IS_INT8
        float recon = ((float)out->data.int8[i] - (float)MODEL_OUT_ZP) * MODEL_OUT_SCALE;
#else
        float recon = out->data.f[i];
#endif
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
        float s = kScale[i] < 1e-8f ? 1.0f : kScale[i];
        x_scaled[i] = (x_raw[i] - kMean[i]) / s;
    }
    return infer_score_scaled(x_scaled, score);
}
