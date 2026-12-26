/* GRU policy: obs -> normalise -> GRU -> 3 x (Linear + ELU) -> Linear. Same maths as torch.nn.GRU. */
#ifndef GRU_POLICY_H
#define GRU_POLICY_H
#include <stdint.h>
typedef struct {
    uint32_t obs, hidden, n1, n2, n3, act;
    float *mean, *inv_std;                 /* obs */
    float *w_ih, *w_hh, *b_ih, *b_hh;      /* 3*hidden rows, order: reset, update, new; weights packed */
    float *w[4], *b[4];
    float *h;                              /* recurrent state */
    float *x, *gi, *gh, *y1, *y2, *y3, *y4;     /* scratch */
    void *mem;
} gru_policy;
int  gru_load(gru_policy *p, const char *path); /* 0 = ok; the state starts at zero */
void gru_reset(gru_policy *p);                  /* call at every policy start */
void gru_step(gru_policy *p, const float *obs, float *action);
void gru_free(gru_policy *p);
#endif
