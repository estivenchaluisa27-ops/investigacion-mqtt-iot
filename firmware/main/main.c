/*
 * Firmware de bring-up ESP32-S3 N16R8 (fase 1: una sola placa, nodo node_1).
 *
 * Hitos cubiertos:
 *   M1 (ok)  : compila y flashea por COM3; apaga el LED RGB WS2812.
 *   M2 (ok)  : se conecta al Wi-Fi (SSID LAB) y al broker Mosquitto del PC;
 *              se suscribe a mirror/node_1/# y publica un mensaje "hello" en
 *              alerts/node_1.
 *   M3 (ok)  : parsea el sobre JSON recibido, mantiene la ventana
 *              deslizante W=50 y calcula las d=12 caracteristicas (misma
 *              formula que src/features.py); las registra por el monitor.
 *
 * M4 (pendiente): inferencia TFLM INT8 sobre el vector de 12 caracteristicas.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "esp_log.h"
#include "esp_err.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_netif_ip_addr.h"
#include "esp_system.h"
#include "nvs_flash.h"
#include "driver/gpio.h"
#include "driver/uart.h"
#include "led_strip.h"
#include "mqtt_client.h"
#include "sdkconfig.h"
#include "cJSON.h"
#include "features.h"
#include "inference.h"
#include "model_config.h"

#if CONFIG_SPIRAM
#include "esp_psram.h"
#endif

static const char *TAG = "node";

/* Resolucion RMT: 10 MHz -> 1 tick = 0.1 us (requerido por WS2812) */
#define LED_STRIP_RMT_RES_HZ (10 * 1000 * 1000)

/* Pines usados por el LED RGB WS2812 en variantes ESP32-S3 N16R8 conocidas */
static const int LED_CANDIDATES[] = { 48, 38, 21, 47 };

static EventGroupHandle_t s_wifi_events;
#define WIFI_CONNECTED_BIT BIT0
#define WIFI_FAIL_BIT      BIT1

static esp_mqtt_client_handle_t s_mqtt = NULL;
static char s_sub_topic[96];
static char s_alert_topic[64];

/* M3: ventana de caracteristicas y buffer de reensamblado del sobre JSON */
static feat_window_t s_window;
static char s_rx_buf[512];
static int s_rx_total = 0;
static int s_rx_got = 0;

/* ------------------------------------------------------------------ */
/* LED RGB                                                             */
/* ------------------------------------------------------------------ */

static void clear_ws2812(int gpio)
{
    led_strip_config_t strip_config = {
        .strip_gpio_num = gpio,
        .max_leds = 1,
        .led_model = LED_MODEL_WS2812,
        .color_component_format = LED_STRIP_COLOR_COMPONENT_FMT_GRB,
        .flags = {
            .invert_out = false,
        },
    };
    led_strip_rmt_config_t rmt_config = {
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = LED_STRIP_RMT_RES_HZ,
        .mem_block_symbols = 0,
        .flags = {
            .with_dma = 0,
        },
    };

    led_strip_handle_t strip = NULL;
    esp_err_t err = led_strip_new_rmt_device(&strip_config, &rmt_config, &strip);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "GPIO%d: no se pudo crear el RMT (%s)", gpio, esp_err_to_name(err));
        return;
    }

    err = led_strip_clear(strip);
    if (err == ESP_OK) {
        ESP_LOGI(TAG, "GPIO%d: WS2812 limpiado (LED apagado)", gpio);
    } else {
        ESP_LOGW(TAG, "GPIO%d: led_strip_clear fallo (%s)", gpio, esp_err_to_name(err));
    }
    led_strip_del(strip);

    gpio_reset_pin((gpio_num_t)gpio);
    gpio_set_direction((gpio_num_t)gpio, GPIO_MODE_OUTPUT);
    gpio_set_level((gpio_num_t)gpio, 0);
}

/* ------------------------------------------------------------------ */
/* Wi-Fi                                                               */
/* ------------------------------------------------------------------ */

static void wifi_event_handler(void *arg, esp_event_base_t event_base,
                               int32_t event_id, void *event_data)
{
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        wifi_event_sta_disconnected_t *ev = (wifi_event_sta_disconnected_t *)event_data;
        ESP_LOGW(TAG, "Wi-Fi desconectado (reason=%d); reintentando en 3 s", ev ? ev->reason : -1);
        xEventGroupClearBits(s_wifi_events, WIFI_CONNECTED_BIT);
        vTaskDelay(pdMS_TO_TICKS(3000));
        esp_wifi_connect();
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *ev = (ip_event_got_ip_t *)event_data;
        ESP_LOGI(TAG, "Wi-Fi conectado. IP=" IPSTR " GW=" IPSTR,
                 IP2STR(&ev->ip_info.ip), IP2STR(&ev->ip_info.gw));
        xEventGroupSetBits(s_wifi_events, WIFI_CONNECTED_BIT);
    }
}

static void wifi_start(void)
{
    s_wifi_events = xEventGroupCreate();

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

    wifi_config_t wifi_config = { 0 };
    strlcpy((char *)wifi_config.sta.ssid, CONFIG_APP_WIFI_SSID, sizeof(wifi_config.sta.ssid));
    strlcpy((char *)wifi_config.sta.password, CONFIG_APP_WIFI_PASSWORD, sizeof(wifi_config.sta.password));
    wifi_config.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;
    wifi_config.sta.pmf_cfg.capable = true;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_LOGI(TAG, "Wi-Fi: conectando a SSID '%s'...", CONFIG_APP_WIFI_SSID);
    ESP_ERROR_CHECK(esp_wifi_start());
}

/* ------------------------------------------------------------------ */
/* MQTT                                                                */
/* ------------------------------------------------------------------ */

static void mqtt_publish_hello(void)
{
    char payload[160];
    snprintf(payload, sizeof(payload),
             "{\"node\":\"%s\",\"event\":\"hello\",\"idf\":\"%s\",\"uptime_ms\":%lu}",
             CONFIG_APP_NODE_ID, esp_get_idf_version(),
             (unsigned long)(esp_timer_get_time() / 1000ULL));
    int msg_id = esp_mqtt_client_publish(s_mqtt, s_alert_topic, payload, 0, 1, 0);
    ESP_LOGI(TAG, "MQTT hello -> %s (msg_id=%d): %s", s_alert_topic, msg_id, payload);
}

/* ------------------------------------------------------------------ */
/* M3: sobre MQTT -> ventana W=50 -> 12 caracteristicas               */
/* ------------------------------------------------------------------ */

static bool parse_envelope(const char *json, feat_envelope_t *env)
{
    cJSON *root = cJSON_Parse(json);
    if (root == NULL || !cJSON_IsObject(root)) {
        cJSON_Delete(root);
        return false;
    }

    bool ok = false;
    cJSON *sc = cJSON_GetObjectItemCaseSensitive(root, "source_client");
    cJSON *tp = cJSON_GetObjectItemCaseSensitive(root, "topic");
    cJSON *qos = cJSON_GetObjectItemCaseSensitive(root, "qos");
    cJSON *ret = cJSON_GetObjectItemCaseSensitive(root, "retain");
    cJSON *pl = cJSON_GetObjectItemCaseSensitive(root, "payload_len");
    cJSON *ts = cJSON_GetObjectItemCaseSensitive(root, "ts");
    cJSON *ev = cJSON_GetObjectItemCaseSensitive(root, "session_event");

    if (!cJSON_IsString(sc) || sc->valuestring == NULL || sc->valuestring[0] == '\0') {
        goto done;
    }
    if (!cJSON_IsString(tp) || tp->valuestring == NULL || tp->valuestring[0] == '\0') {
        goto done;
    }
    size_t tlen = strlen(tp->valuestring);
    if (tlen == 0 || tlen >= FEAT_TOPIC_MAX) {
        goto done;
    }
    if (!cJSON_IsNumber(qos) || !cJSON_IsNumber(ret) || !cJSON_IsNumber(pl) || !cJSON_IsNumber(ts)) {
        goto done;
    }

    double q = qos->valuedouble;
    double r = ret->valuedouble;
    double p = pl->valuedouble;
    double t = ts->valuedouble;

    if (!isfinite(q) || q != (double)(int)q || q < 0.0 || q > 2.0) {
        goto done;
    }
    if (!isfinite(r) || !(r == 0.0 || r == 1.0)) {
        goto done;
    }
    if (!isfinite(p) || p != (double)(unsigned long long)p || p < 0.0 || p > 4294967295.0) {
        goto done;
    }
    if (!isfinite(t) || t < 0.0) {
        goto done;
    }
    if (!cJSON_IsString(ev) || ev->valuestring == NULL) {
        goto done;
    }

    uint8_t evcode;
    if (strcmp(ev->valuestring, "publish") == 0) {
        evcode = FEAT_EV_PUBLISH;
    } else if (strcmp(ev->valuestring, "subscribe") == 0) {
        evcode = FEAT_EV_SUBSCRIBE;
    } else if (strcmp(ev->valuestring, "connect") == 0) {
        evcode = FEAT_EV_CONNECT;
    } else if (strcmp(ev->valuestring, "disconnect") == 0) {
        evcode = FEAT_EV_DISCONNECT;
    } else if (strcmp(ev->valuestring, "auth_fail") == 0) {
        evcode = FEAT_EV_AUTH_FAIL;
    } else {
        goto done;
    }

    memset(env, 0, sizeof(*env));
    env->ts_ms = t;
    strlcpy(env->topic, tp->valuestring, sizeof(env->topic));
    env->qos = (uint8_t)q;
    env->retain = (uint8_t)r;
    env->payload_len = (uint32_t)p;
    env->event = evcode;
    ok = true;

done:
    cJSON_Delete(root);
    return ok;
}

static void process_envelope(const char *json, int len)
{
    feat_envelope_t env;
    if (!parse_envelope(json, &env)) {
        ESP_LOGW(TAG, "sobre MQTT invalido (%d B); ignorado", len);
        return;
    }

    float f[FEAT_DIM];
    int r = feat_window_push(&s_window, &env, f);
    if (r < 0) {
        ESP_LOGW(TAG, "sobre ignorado: ts no monotona");
        return;
    }
    if (r == 0) {
        ESP_LOGI(TAG, "sobre OK (%u/%u) topic=%s qos=%u retain=%u payload_len=%u",
                 (unsigned)s_window.count, (unsigned)FEAT_WINDOW,
                 env.topic, (unsigned)env.qos, (unsigned)env.retain,
                 (unsigned)env.payload_len);
        return;
    }

    /* Mismos 12 valores y mismo orden que FEATURE_NAMES en src/features.py */
    ESP_LOGI(TAG, "FEAT_A pub=%.4f sub=%.4f ia_mean=%.4f ia_std=%.4f tlen=%.4f tdepth=%.4f",
             f[0], f[1], f[2], f[3], f[4], f[5]);
    ESP_LOGI(TAG, "FEAT_B ntop=%.4f ent=%.4f qos=%.4f retain=%.4f plen=%.4f plen_std=%.4f",
             f[6], f[7], f[8], f[9], f[10], f[11]);

    /* M4: inferencia TFLM AE12 y umbral de despliegue generado en model_config.h */
    float score = 0.0f;
    int64_t t0 = esp_timer_get_time();
    int irc = infer_score_raw(f, &score);
    int64_t dt_us = esp_timer_get_time() - t0;
    const float thr = DEPLOY_THRESHOLD;
    if (irc == 0) {
        ESP_LOGI(TAG, "M4 model=%s score=%.6f thr=%.6f anomaly=%d infer_us=%lld",
                 MODEL_NAME, score, thr, score >= thr ? 1 : 0, (long long)dt_us);
    } else {
        ESP_LOGW(TAG, "M4 inferencia fallo rc=%d", irc);
    }
}

static void mqtt_event_handler(void *args, esp_event_base_t base, int32_t event_id, void *event_data)
{
    esp_mqtt_event_handle_t event = (esp_mqtt_event_handle_t)event_data;

    switch ((esp_mqtt_event_id_t)event_id) {
    case MQTT_EVENT_CONNECTED:
        ESP_LOGI(TAG, "MQTT conectado a %s como '%s'", CONFIG_APP_BROKER_URI, CONFIG_APP_MQTT_USERNAME);
        esp_mqtt_client_subscribe(s_mqtt, s_sub_topic, 1);
        ESP_LOGI(TAG, "MQTT suscrito a %s (QoS 1)", s_sub_topic);
        mqtt_publish_hello();
        break;
    case MQTT_EVENT_DISCONNECTED:
        ESP_LOGW(TAG, "MQTT desconectado (se reintenta automaticamente)");
        break;
    case MQTT_EVENT_SUBSCRIBED:
        ESP_LOGI(TAG, "MQTT SUBACK msg_id=%d", event->msg_id);
        break;
    case MQTT_EVENT_PUBLISHED:
        ESP_LOGI(TAG, "MQTT PUBACK msg_id=%d", event->msg_id);
        break;
    case MQTT_EVENT_DATA: {
        /* Reensambla payloads fragmentados en s_rx_buf y procesa el sobre */
        int offset = event->current_data_offset >= 0 ? event->current_data_offset : 0;
        int total = event->total_data_len > 0 ? event->total_data_len : event->data_len;
        if (offset == 0) {
            s_rx_total = 0;
            s_rx_got = 0;
            if (total <= 0 || total >= (int)sizeof(s_rx_buf)) {
                ESP_LOGW(TAG, "sobre demasiado grande (%d B); ignorado", total);
                break;
            }
            s_rx_total = total;
        }
        if (event->data == NULL || event->data_len <= 0 || s_rx_total <= 0 ||
            offset + event->data_len > (int)sizeof(s_rx_buf) - 1) {
            s_rx_total = 0;
            break;
        }
        memcpy(s_rx_buf + offset, event->data, (size_t)event->data_len);
        s_rx_got = offset + event->data_len;
        if (s_rx_got >= s_rx_total) {
            s_rx_buf[s_rx_total] = '\0';
            process_envelope(s_rx_buf, s_rx_total);
            s_rx_total = 0;
        }
        break;
    }
    case MQTT_EVENT_ERROR:
        if (event->error_handle) {
            ESP_LOGE(TAG, "MQTT error: type=%d tls=%d sock_errno=%d",
                     event->error_handle->error_type,
                     event->error_handle->esp_tls_last_esp_err,
                     event->error_handle->esp_transport_sock_errno);
        } else {
            ESP_LOGE(TAG, "MQTT error (sin detalle)");
        }
        break;
    default:
        break;
    }
}

static void mqtt_start(void)
{
    esp_mqtt_client_config_t cfg = {
        .broker.address.uri = CONFIG_APP_BROKER_URI,
        .credentials.username = CONFIG_APP_MQTT_USERNAME,
        .credentials.client_id = CONFIG_APP_NODE_ID,
        .credentials.authentication.password = CONFIG_APP_MQTT_PASSWORD,
        .session.keepalive = 30,
        .network.reconnect_timeout_ms = 3000,
    };

    s_mqtt = esp_mqtt_client_init(&cfg);
    ESP_ERROR_CHECK(s_mqtt ? ESP_OK : ESP_FAIL);
    ESP_ERROR_CHECK(esp_mqtt_client_register_event(s_mqtt, ESP_EVENT_ANY_ID, mqtt_event_handler, NULL));
    ESP_LOGI(TAG, "MQTT: conectando a %s como '%s'...", CONFIG_APP_BROKER_URI, CONFIG_APP_MQTT_USERNAME);
    ESP_ERROR_CHECK(esp_mqtt_client_start(s_mqtt));
}

/* ------------------------------------------------------------------ */
/* Modo laboratorio TFLM por consola (build MQTTSTF_LAB=1)             */
/* Comandos: lineas de 12 features escaladas -> SCORE; BENCH -> latencia */
/* y marcadores IDLE/WORK para INA219; END -> LAB_DONE. Wi-Fi off.      */
/* ------------------------------------------------------------------ */
#ifdef APP_TFLM_LAB
#define LAB_N_INFER 1000
#define LAB_IDLE_MS 5000
#define LAB_DIM 12

static uint32_t s_lat[LAB_N_INFER];
static uint32_t s_all_lat[LAB_N_INFER * 3];

static int lab_read_line(char *line, int cap)
{
    int n = 0;
    while (n < cap - 1) {
        int c = 0;
        int r = uart_read_bytes(UART_NUM_0, &c, 1, pdMS_TO_TICKS(100));
        if (r == 1) {
            if (c == '\n') break;
            if (c != '\r') line[n++] = (char)c;
        }
    }
    line[n] = '\0';
    return n;
}

static int lab_cmp_u32(const void *a, const void *b)
{
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    return (va > vb) - (va < vb);
}

static void lab_stats(const char *tag, int rep, uint32_t *v, int n, uint64_t duration_us)
{
    uint64_t sum = 0;
    uint32_t vmin = v[0], vmax = v[0];
    for (int i = 0; i < n; i++) {
        sum += v[i];
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
    }
    qsort(v, (size_t)n, sizeof(uint32_t), lab_cmp_u32);
    int i50 = (n * 50 + 99) / 100 - 1;
    int i95 = (n * 95 + 99) / 100 - 1;
    if (i50 < 0) i50 = 0;
    if (i95 < 0) i95 = 0;
    printf("%s rep=%d n=%d p50_us=%lu p95_us=%lu mean_us=%.3f min_us=%lu max_us=%lu duration_us=%llu\n",
           tag, rep, n, (unsigned long)v[i50], (unsigned long)v[i95],
           (double)sum / (double)n, (unsigned long)vmin, (unsigned long)vmax,
           (unsigned long long)duration_us);
    fflush(stdout);
}

static void lab_bench(void)
{
    float x[LAB_DIM];
    for (int i = 0; i < LAB_DIM; i++) x[i] = kGoldenScaled[i];
    float score = 0.0f;
    uint32_t checksum = 0;
    for (int i = 0; i < 50; i++) {
        if (infer_score_scaled(x, &score) == 0) checksum += (uint32_t)(score * 1000.0f);
    }
    uint32_t heap_before = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    int total = 0;
    for (int rep = 1; rep <= 3; rep++) {
        int64_t t0 = esp_timer_get_time();
        for (int i = 0; i < LAB_N_INFER; i++) {
            int64_t a = esp_timer_get_time();
            int rc = infer_score_scaled(x, &score);
            int64_t b = esp_timer_get_time();
            s_lat[i] = (rc == 0) ? (uint32_t)(b - a) : 0;
            if (rc == 0) checksum += (uint32_t)(score * 1000.0f);
        }
        int64_t t1 = esp_timer_get_time();
        for (int i = 0; i < LAB_N_INFER; i++) s_all_lat[total + i] = s_lat[i];
        total += LAB_N_INFER;
        printf("LAT_RAW_BEGIN rep=%d\n", rep);
        for (int i = 0; i < LAB_N_INFER; i++) {
            printf("LAT_RAW rep=%d i=%d us=%lu\n", rep, i, (unsigned long)s_lat[i]);
            if ((i & 15) == 15) vTaskDelay(1);
        }
        printf("LAT_RAW_END rep=%d\n", rep);
        lab_stats("LAT_REP", rep, s_lat, LAB_N_INFER, (uint64_t)(t1 - t0));
    }
    uint64_t sum_all = 0;
    for (int i = 0; i < total; i++) sum_all += s_all_lat[i];
    lab_stats("LAT_POOLED", 0, s_all_lat, total, sum_all);
    printf("LAT_DONE checksum=%lu heap_before=%lu heap_after=%lu\n",
           (unsigned long)checksum, (unsigned long)heap_before,
           (unsigned long)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    fflush(stdout);

    for (int rep = 1; rep <= 3; rep++) {
        printf("ENERGY_IDLE_START rep=%d ms=%d\n", rep, LAB_IDLE_MS);
        fflush(stdout);
        vTaskDelay(pdMS_TO_TICKS(LAB_IDLE_MS));
        printf("ENERGY_IDLE_END rep=%d\n", rep);
        fflush(stdout);
        printf("ENERGY_WORK_START rep=%d n=%d\n", rep, LAB_N_INFER);
        fflush(stdout);
        int64_t w0 = esp_timer_get_time();
        for (int i = 0; i < LAB_N_INFER; i++) {
            if (infer_score_scaled(x, &score) == 0) checksum += (uint32_t)(score * 1000.0f);
        }
        int64_t w1 = esp_timer_get_time();
        printf("ENERGY_WORK_END rep=%d duration_us=%llu checksum=%lu\n", rep,
               (unsigned long long)(w1 - w0), (unsigned long)checksum);
        fflush(stdout);
    }
    printf("BENCH_DONE\n");
    fflush(stdout);
}

static void lab_loop(void)
{
    char line[512];
    esp_err_t uerr = uart_driver_install(UART_NUM_0, 4096, 0, 0, NULL, 0);
    ESP_LOGI(TAG, "LAB uart_driver_install=%d", (int)uerr);
    printf("LAB_READY TFLM model=%s int8=%d\n", MODEL_NAME, MODEL_IS_INT8);
    fflush(stdout);
    while (true) {
        lab_read_line(line, sizeof(line));
        if (strncmp(line, "END", 3) == 0) {
            printf("LAB_DONE\n");
            fflush(stdout);
            break;
        }
        if (strncmp(line, "BENCH", 5) == 0) {
            lab_bench();
            continue;
        }
        if (line[0] == '\0') continue;
        float x[12];
        char *p = line;
        bool ok = true;
        for (int i = 0; i < 12; i++) {
            while (*p == ' ' || *p == ',' || *p == '\t') p++;
            if (*p == '\0') { ok = false; break; }
            char *endp = NULL;
            x[i] = strtof(p, &endp);
            if (endp == p) { ok = false; break; }
            p = endp;
        }
        if (!ok) {
            printf("ERR\n");
            fflush(stdout);
            continue;
        }
        float score = 0.0f;
        int rc = infer_score_scaled(x, &score);
        printf("SCORE %.9g %d\n", (double)score, rc);
        fflush(stdout);
    }
}
#endif

/* ------------------------------------------------------------------ */
/* app_main                                                            */
/* ------------------------------------------------------------------ */

void app_main(void)
{
    ESP_LOGI(TAG, "ESP-IDF %s | firmware nodo '%s'", esp_get_idf_version(), CONFIG_APP_NODE_ID);
    feat_window_init(&s_window);
    ESP_LOGI(TAG, "M3: ventana W=%d, d=%d caracteristicas", FEAT_WINDOW, FEAT_DIM);
    uint32_t heap_pre = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    uint32_t heap_min_pre = (uint32_t)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
    int irc = infer_init();
    uint32_t heap_post = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    uint32_t heap_min_post = (uint32_t)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
    ESP_LOGI(TAG, "M4: infer_init rc=%d arena_usada=%d B model=%s int8=%d",
             irc, infer_arena_used_bytes(), MODEL_NAME, MODEL_IS_INT8);
    if (irc == 0) {
        float gscore = 0.0f;
        int grc = infer_score_scaled(kGoldenScaled, &gscore);
        ESP_LOGI(TAG, "M4 golden rc=%d model=%s score=%.9f expected=%.9f",
                 grc, MODEL_NAME, gscore, (double)GOLDEN_EXPECTED_SCORE);
        printf("LAB_GOLDEN rc=%d score=%.9f expected=%.9f\n", grc, (double)gscore,
               (double)GOLDEN_EXPECTED_SCORE);
        fflush(stdout);
    }

#ifdef APP_TFLM_LAB
    printf("LAB_BOOT model=%s int8=%d arena_used=%d arena_size=%d heap_free_pre=%lu "
           "heap_free_post=%lu heap_min_pre=%lu heap_min_post=%lu stack_hwm=%lu wifi=off\n",
           MODEL_NAME, MODEL_IS_INT8, infer_arena_used_bytes(), 32768,
           (unsigned long)heap_pre, (unsigned long)heap_post,
           (unsigned long)heap_min_pre, (unsigned long)heap_min_post,
           (unsigned long)uxTaskGetStackHighWaterMark(NULL));
    fflush(stdout);
    if (irc == 0) {
        lab_loop();
        vTaskDelay(portMAX_DELAY);
    }
#else
    (void)heap_pre; (void)heap_post; (void)heap_min_pre; (void)heap_min_post;
#endif

    esp_chip_info_t chip;
    esp_chip_info(&chip);
    ESP_LOGI(TAG, "Chip: model=%d cores=%d rev=v%d.%d",
             (int)chip.model, chip.cores, chip.revision / 100, chip.revision % 100);

    uint32_t flash_size = 0;
    if (esp_flash_get_size(NULL, &flash_size) == ESP_OK) {
        ESP_LOGI(TAG, "Flash fisica: %lu MB", (unsigned long)(flash_size / (1024 * 1024)));
    }
#if CONFIG_SPIRAM
    if (esp_psram_is_initialized()) {
        ESP_LOGI(TAG, "PSRAM: %u MB", (unsigned)(esp_psram_get_size() / (1024 * 1024)));
    }
#endif
    ESP_LOGI(TAG, "Heap libre: interno=%u B, PSRAM=%u B",
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    /* 1) LED RGB apagado (pedido explicito, se mantiene en todos los arranques) */
    for (size_t i = 0; i < sizeof(LED_CANDIDATES) / sizeof(LED_CANDIDATES[0]); i++) {
        clear_ws2812(LED_CANDIDATES[i]);
    }

    /* 2) NVS + Wi-Fi */
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    wifi_start();

    EventBits_t bits = xEventGroupWaitBits(s_wifi_events, WIFI_CONNECTED_BIT,
                                           pdFALSE, pdTRUE, portMAX_DELAY);
    if (bits & WIFI_CONNECTED_BIT) {
        /* 3) MQTT */
        snprintf(s_sub_topic, sizeof(s_sub_topic), "mirror/%s/#", CONFIG_APP_NODE_ID);
        snprintf(s_alert_topic, sizeof(s_alert_topic), "alerts/%s", CONFIG_APP_NODE_ID);
        mqtt_start();
    }

    /* 4) Bucle principal: solo latido y metricas basicas */
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(15000));
        wifi_ap_record_t ap;
        int rssi = 0;
        if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
            rssi = ap.rssi;
        }
        ESP_LOGI(TAG, "alive | heap interno=%u B | RSSI=%d dBm",
                 (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), rssi);
    }
}
