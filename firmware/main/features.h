/*
 * Ventana deslizante W=50 y vector de d=12 caracteristicas MQTT.
 *
 * Referencia exacta: src/features.py (Python). Las formulas y el orden de
 * las 12 salidas deben permanecer identicos en ambos lados.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define FEAT_WINDOW 50
#define FEAT_DIM 12
#define FEAT_TOPIC_MAX 64 /* 63 bytes utiles + NUL, igual que MAX_TOPIC_BYTES */

typedef enum {
    FEAT_EV_PUBLISH = 0,
    FEAT_EV_SUBSCRIBE = 1,
    FEAT_EV_CONNECT = 2,
    FEAT_EV_DISCONNECT = 3,
    FEAT_EV_AUTH_FAIL = 4,
} feat_event_t;

typedef struct {
    double ts_ms;
    char topic[FEAT_TOPIC_MAX];
    uint32_t payload_len;
    uint8_t qos;
    uint8_t retain;
    uint8_t event;
} feat_envelope_t;

typedef struct {
    feat_envelope_t ring[FEAT_WINDOW];
    size_t head;   /* proximo indice a escribir */
    size_t count;  /* 0..FEAT_WINDOW */
    bool has_last_ts;
    double last_ts_ms;
} feat_window_t;

void feat_window_init(feat_window_t *win);

/*
 * Agrega un sobre a la ventana.
 * Retorna:
 *   1  si la ventana quedo llena y dejo el vector en out[FEAT_DIM]
 *   0  si aun no hay FEAT_WINDOW sobres
 *  -1  si ts_ms es menor que el ultimo ts aceptado (sobre ignorado)
 */
int feat_window_push(feat_window_t *win, const feat_envelope_t *env, float out[FEAT_DIM]);
