#include "features.h"

#include <math.h>
#include <string.h>

void feat_window_init(feat_window_t *win)
{
    memset(win, 0, sizeof(*win));
}

/* k=0 es el sobre mas antiguo de la ventana, k=count-1 el mas reciente. */
static const feat_envelope_t *feat_at(const feat_window_t *win, size_t k)
{
    if (win->count < FEAT_WINDOW) {
        return &win->ring[k];
    }
    return &win->ring[(win->head + k) % FEAT_WINDOW];
}

static void compute_features(const feat_window_t *win, float out[FEAT_DIM])
{
    const size_t n = FEAT_WINDOW;
    const feat_envelope_t *first = feat_at(win, 0);
    const feat_envelope_t *last = feat_at(win, n - 1);

    double span_ms = last->ts_ms - first->ts_ms;
    if (span_ms < 1.0) {
        span_ms = 1.0;
    }
    double span_s = span_ms / 1000.0;

    size_t n_publish = 0;
    size_t n_subscribe = 0;
    size_t n_retain = 0;
    double sum_topic_len = 0.0;
    double sum_topic_depth = 0.0;
    double sum_qos = 0.0;
    double sum_payload = 0.0;

    for (size_t k = 0; k < n; k++) {
        const feat_envelope_t *e = feat_at(win, k);
        if (e->event == FEAT_EV_PUBLISH) {
            n_publish++;
        } else if (e->event == FEAT_EV_SUBSCRIBE) {
            n_subscribe++;
        }
        if (e->retain == 1) {
            n_retain++;
        }
        sum_topic_len += (double)strlen(e->topic);
        size_t depth = 1;
        for (const char *p = e->topic; *p; p++) {
            if (*p == '/') {
                depth++;
            }
        }
        sum_topic_depth += (double)depth;
        sum_qos += (double)e->qos;
        sum_payload += (double)e->payload_len;
    }

    double publish_rate = (double)n_publish / span_s;
    double subscribe_rate = (double)n_subscribe / span_s;

    double sum_diff = 0.0;
    double sum_diff_sq = 0.0;
    const size_t n_diffs = n - 1;
    for (size_t k = 1; k < n; k++) {
        double d = feat_at(win, k)->ts_ms - feat_at(win, k - 1)->ts_ms;
        sum_diff += d;
        sum_diff_sq += d * d;
    }
    double inter_mean = sum_diff / (double)n_diffs;
    double inter_var = sum_diff_sq / (double)n_diffs - inter_mean * inter_mean;
    if (inter_var < 0.0) {
        inter_var = 0.0;
    }
    double inter_std = sqrt(inter_var);

    /* Topicos distintos y entropia de Shannon (bits) */
    size_t distinct = 0;
    double entropy = 0.0;
    for (size_t i = 0; i < n; i++) {
        bool seen = false;
        for (size_t j = 0; j < i; j++) {
            if (strcmp(feat_at(win, i)->topic, feat_at(win, j)->topic) == 0) {
                seen = true;
                break;
            }
        }
        if (seen) {
            continue;
        }
        distinct++;
        size_t c = 0;
        for (size_t j = i; j < n; j++) {
            if (strcmp(feat_at(win, i)->topic, feat_at(win, j)->topic) == 0) {
                c++;
            }
        }
        double p = (double)c / (double)n;
        entropy -= p * log2(p);
    }

    double topic_len_mean = sum_topic_len / (double)n;
    double topic_depth_mean = sum_topic_depth / (double)n;
    double qos_mean = sum_qos / (double)n;
    double retain_ratio = (double)n_retain / (double)n;
    double payload_mean = sum_payload / (double)n;

    double payload_sq = 0.0;
    for (size_t k = 0; k < n; k++) {
        double v = (double)feat_at(win, k)->payload_len;
        payload_sq += (v - payload_mean) * (v - payload_mean);
    }
    double payload_std = sqrt(payload_sq / (double)n);

    out[0] = (float)publish_rate;
    out[1] = (float)subscribe_rate;
    out[2] = (float)inter_mean;
    out[3] = (float)inter_std;
    out[4] = (float)topic_len_mean;
    out[5] = (float)topic_depth_mean;
    out[6] = (float)distinct;
    out[7] = (float)entropy;
    out[8] = (float)qos_mean;
    out[9] = (float)retain_ratio;
    out[10] = (float)payload_mean;
    out[11] = (float)payload_std;
}

int feat_window_push(feat_window_t *win, const feat_envelope_t *env, float out[FEAT_DIM])
{
    if (win->has_last_ts && env->ts_ms < win->last_ts_ms) {
        return -1;
    }
    win->ring[win->head] = *env;
    win->head = (win->head + 1) % FEAT_WINDOW;
    if (win->count < FEAT_WINDOW) {
        win->count++;
    }
    win->has_last_ts = true;
    win->last_ts_ms = env->ts_ms;

    if (win->count < FEAT_WINDOW) {
        return 0;
    }
    compute_features(win, out);
    return 1;
}
