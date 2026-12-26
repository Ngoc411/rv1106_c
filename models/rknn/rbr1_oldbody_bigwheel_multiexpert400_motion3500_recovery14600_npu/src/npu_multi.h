/* Multi-expert on the RV1106 NPU: driving GRU + get-up GRU + selector. One robot, one thread, 100 Hz. Never touches motors. */
#ifndef NPU_MULTI_H
#define NPU_MULTI_H
int  npu_multi_open(const char *model_dir);                      /* 0 = ok; leaves everything reset */
void npu_multi_reset(void);                                      /* once before every start of the control loop, never while it runs */
int  npu_multi_step(const float obs[109], float action[6]);      /* 0 = driving, 1 = getting up, -1 = NPU error: action is not valid, stop the motors */
void npu_multi_close(void);
#endif
