/* npu_check MODEL_DIR : replays test_case.bin (raw sensors) on the NPU and compares with the float32 answers stored in it. No motors. Also the shortest example of how to call the library. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "npu_multi.h"
int main(int c, char **v)
{
    char p[512]; int h[2], wrong = 0, bad = 0; float r[116], a[6]; double top[2] = {0}, ms = 0, slow = 0; long n = 0; if (c != 2 || npu_multi_open(v[1])) return 2;
    snprintf(p, sizeof p, "%s/test_case.bin", v[1]); FILE *f = fopen(p, "rb"); if (!f || fread(h, 4, 2, f) != 2) return 2;     /* runs, ticks; then rows of obs[109], action[6], mode */
    for (int e = 0; e < h[0]; e++) {
        npu_multi_reset(); int differs = 0;
        for (int t = 0; t < h[1]; t++) {
            if (fread(r, 4, 116, f) != 116) return 2;
            struct timespec x, y; clock_gettime(CLOCK_MONOTONIC, &x); int m = npu_multi_step(r, a); clock_gettime(CLOCK_MONOTONIC, &y); if (m < 0) return 3;
            double d = (y.tv_sec - x.tv_sec) * 1e3 + (y.tv_nsec - x.tv_nsec) * 1e-6; ms += d; if (d > slow) slow = d; n++;
            if (m != (r[115] > .5f)) { wrong++; differs = 1; } if (differs) continue;
            for (int i = 0; i < 6; i++) { double q = fabs(a[i] - r[109 + i]); if (q > top[m]) top[m] = q; }
        }
    }
    bad = wrong || top[0] > .01 || top[1] > .06; printf("%ld ticks | largest difference to float32: driving %.4f, getting up %.4f | ticks with another model chosen %d | time mean %.2f ms, max %.2f ms\n%s\n", n, top[0], top[1], wrong, ms / n, slow, bad ? "FAIL" : "PASS");
    npu_multi_close(); return bad;
}
