/*
 * Firmware de bring-up ESP32-S3 N16R8 (fase 1: una sola placa, nodo node_1).
 *
 * Hitos cubiertos:
 *   M1 (ok)  : compila y flashea por COM3; apaga el LED RGB WS2812.
 *   M2       : se conecta al Wi-Fi (SSID LAB) y al broker Mosquitto del PC;
 *              se suscribe a mirror/node_1/# y publica un mensaje "hello" en
 *              alerts/node_1.
 *
 * M3/M4 (pendiente): ventana W=50 + features d=12 + inferencia TFLM INT8.
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>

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
#include "led_strip.h"
#include "mqtt_client.h"
#include "sdkconfig.h"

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
        int tlen = event->topic_len > 0 ? event->topic_len : 0;
        int dlen = event->data_len > 0 ? event->data_len : 0;
        if (tlen > 600) tlen = 600;
        if (dlen > 600) dlen = 600;
        ESP_LOGI(TAG, "MQTT DATA topic=%.*s (%d B): %.*s",
                 tlen, event->topic ? event->topic : "", event->data_len,
                 dlen, event->data ? event->data : "");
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
/* app_main                                                            */
/* ------------------------------------------------------------------ */

void app_main(void)
{
    ESP_LOGI(TAG, "ESP-IDF %s | firmware nodo '%s'", esp_get_idf_version(), CONFIG_APP_NODE_ID);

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
