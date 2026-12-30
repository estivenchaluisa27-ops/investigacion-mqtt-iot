/*
 * Firmware de bring-up ESP32-S3 N16R8 (fase 1: una sola placa).
 *
 * Objetivo actual (M1):
 *   1. Confirmar que el toolchain compila y flashea por COM3.
 *   2. Apagar el LED RGB WS2812 de la placa (candidatos GPIO 48 / 38 / 21 / 47).
 *   3. Imprimir informacion real de chip, flash, PSRAM y heap.
 *
 * La inferencia TFLM y el cliente MQTT se agregan en hitos posteriores.
 */

#include <stdio.h>
#include <stdint.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_err.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "driver/gpio.h"
#include "led_strip.h"
#include "sdkconfig.h"

#if CONFIG_SPIRAM
#include "esp_psram.h"
#endif

static const char *TAG = "bringup";

/* Resolucion RMT: 10 MHz -> 1 tick = 0.1 us (requerido por WS2812) */
#define LED_STRIP_RMT_RES_HZ (10 * 1000 * 1000)

/* Pines usados por el LED RGB WS2812 en las variantes ESP32-S3 N16R8 conocidas */
static const int LED_CANDIDATES[] = { 48, 38, 21, 47 };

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
        .mem_block_symbols = 0, /* 0 = tamano por defecto del driver */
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

    /* Dejar la linea en bajo para que el LED no capture ruido */
    gpio_reset_pin((gpio_num_t)gpio);
    gpio_set_direction((gpio_num_t)gpio, GPIO_MODE_OUTPUT);
    gpio_set_level((gpio_num_t)gpio, 0);
}

void app_main(void)
{
    ESP_LOGI(TAG, "ESP-IDF %s | bring-up ESP32-S3 N16R8", esp_get_idf_version());

    esp_chip_info_t chip;
    esp_chip_info(&chip);
    ESP_LOGI(TAG, "Chip: model=%d cores=%d rev=v%d.%d",
             (int)chip.model, chip.cores,
             chip.revision / 100, chip.revision % 100);

    uint32_t flash_size = 0;
    if (esp_flash_get_size(NULL, &flash_size) == ESP_OK) {
        ESP_LOGI(TAG, "Flash fisica: %lu MB", (unsigned long)(flash_size / (1024 * 1024)));
    }

#if CONFIG_SPIRAM
    if (esp_psram_is_initialized()) {
        ESP_LOGI(TAG, "PSRAM: %u MB", (unsigned)(esp_psram_get_size() / (1024 * 1024)));
    } else {
        ESP_LOGW(TAG, "PSRAM habilitada en config pero NO inicializada");
    }
#endif

    ESP_LOGI(TAG, "Heap libre: interno=%u B, PSRAM=%u B",
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    /* Apagar LED RGB en los pines candidatos */
    for (size_t i = 0; i < sizeof(LED_CANDIDATES) / sizeof(LED_CANDIDATES[0]); i++) {
        clear_ws2812(LED_CANDIDATES[i]);
    }
    ESP_LOGI(TAG, "Secuencia de apagado de LED RGB completada");

    /* Quedarse a la espera; el monitor serie debe mostrar este mensaje */
    ESP_LOGI(TAG, "Bring-up OK. Firmware en espera (sin WiFi/MQTT/TFLM todavia).");
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(10000));
        ESP_LOGI(TAG, "alive | heap libre interno=%u B",
                 (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    }
}
