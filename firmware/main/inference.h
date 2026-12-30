#pragma once

#ifdef __cplusplus
extern "C" {
#endif

int infer_init(void);
int infer_score_scaled(const float *x_scaled, float *score);
int infer_score_raw(const float *x_raw, float *score);
int infer_arena_used_bytes(void);

#ifdef __cplusplus
}
#endif
