/* Inferencia TFLM INT8 para VAE v3.1 (12 -> 32 -> 16 -> mu/logvar 8 -> 16 -> 32 -> 12).
 * Score = MSE(recon) + 0.3 * KL(mu, logvar), z = mu. */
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
#define LATENT_DIM 8

/* Scaler raw12 de out/fase1_v3_train/scalers.json (train benigno v2). */
static const float kMean[AE_DIM] = {
    9.025837483462626f, 0.3607335172481882f, 115.23536989795917f,
    26.815835199421443f, 12.0f, 3.0f,
    2.078125f, 0.9064331429150553f, 0.15530625000000003f,
    0.0f, 24.23191875f, 5.832185837690642f
};
static const float kStd[AE_DIM] = {
    2.3288833393290784f, 0.1075136654938825f, 25.900678949496104f,
    6.78065640471748f, 1.0f, 1.0f,
    0.8159482118216818f, 0.6356429169449906f, 0.10926043982584685f,
    1.0f, 4.072473120647752f, 1.1939916162355155f
};

/* Cuantizacion del modelo INT8 (out/fase1_v31_int8/v31_int8_parity.json). */
static const float kInputScale = 0.01963970996439457f;
static const int32_t kInputZeroPoint = -15;
static const float kMuScale = 0.01576545089483261f;
static const int32_t kMuZeroPoint = -9;
static const float kReconScale = 0.015002242289483547f;
static const int32_t kReconZeroPoint = -10;
static const float kLogvarScale = 0.011036436073482037f;
static const int32_t kLogvarZeroPoint = 102;

static uint8_t s_arena[TENSOR_ARENA_SIZE] __attribute__((aligned(16)));
static tflite::MicroMutableOpResolver<1> s_resolver;
static tflite::MicroInterpreter *s_interp = nullptr;
static int s_mu_idx = -1;
static int s_recon_idx = -1;
static int s_logvar_idx = -1;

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
    s_mu_idx = s_recon_idx = s_logvar_idx = -1;
    for (int i = 0; i < s_interp->outputs_size(); i++) {
        TfLiteTensor *t = s_interp->output(i);
        int last = t->dims->data[t->dims->size - 1];
        if (last == AE_DIM) {
            s_recon_idx = i;
        } else if (last == LATENT_DIM) {
            if (t->params.zero_point == kMuZeroPoint) s_mu_idx = i;
            else if (t->params.zero_point == kLogvarZeroPoint) s_logvar_idx = i;
        }
    }
    if (s_mu_idx < 0 || s_recon_idx < 0 || s_logvar_idx < 0) {
        ESP_LOGE(TAG, "salidas VAE no reconocidas: mu=%d recon=%d logvar=%d",
                 s_mu_idx, s_recon_idx, s_logvar_idx);
        return -5;
    }
    ESP_LOGI(TAG, "TFLM VAE listo: arena_usada=%u B de %u B (salidas mu=%d recon=%d logvar=%d)",
             (unsigned)s_interp->arena_used_bytes(), (unsigned)TENSOR_ARENA_SIZE,
             s_mu_idx, s_recon_idx, s_logvar_idx);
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
    for (int i = 0; i < AE_DIM; i++) {
        float q = roundf(x_scaled[i] / kInputScale) + (float)kInputZeroPoint;
        if (q < -128.0f) q = -128.0f;
        if (q > 127.0f) q = 127.0f;
        input->data.int8[i] = (int8_t)q;
    }
    if (s_interp->Invoke() != kTfLiteOk) {
        return -3;
    }
    TfLiteTensor *t_mu = s_interp->output(s_mu_idx);
    TfLiteTensor *t_recon = s_interp->output(s_recon_idx);
    TfLiteTensor *t_logvar = s_interp->output(s_logvar_idx);
    float err = 0.0f;
    for (int i = 0; i < AE_DIM; i++) {
        float recon = ((float)t_recon->data.int8[i] - (float)kReconZeroPoint) * kReconScale;
        float d = x_scaled[i] - recon;
        err += d * d;
    }
    float mse = err / (float)AE_DIM;
    float kl = 0.0f;
    for (int i = 0; i < LATENT_DIM; i++) {
        float mu = ((float)t_mu->data.int8[i] - (float)kMuZeroPoint) * kMuScale;
        float logvar = ((float)t_logvar->data.int8[i] - (float)kLogvarZeroPoint) * kLogvarScale;
        if (logvar > 15.0f) logvar = 15.0f;
        if (logvar < -15.0f) logvar = -15.0f;
        kl += 1.0f + logvar - mu * mu - expf(logvar);
    }
    kl *= -0.5f;
    *score = mse + 0.3f * kl;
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
