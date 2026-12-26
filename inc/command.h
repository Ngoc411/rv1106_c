/*
 * The live operator command (vx vy wz pitch roll), shared by its sources (gamepad.c, the runner's UDP receiver, the
 * follow programs) and the policy runner. Its limits are in config/limits.h. Every source ramps its own command.
 */
#ifndef COMMAND_H
#define COMMAND_H

#include <math.h>

#include "config/limits.h"

/* order of the command array (command.py CMD_NAMES) */
enum { CMD_VX, CMD_VY, CMD_WZ, CMD_PITCH, CMD_ROLL, CMD_COUNT };

static const char *const CMD_NAMES[CMD_COUNT] = {"vx", "vy", "wz", "pitch", "roll"};

/* the command dt seconds later, on its way to target: accel away from 0, decel toward 0 (each per second; 0 = no ramp).
 * A change of direction goes through 0 without waiting there. */
static inline double command_ramp(double now, double target, double accel, double decel, double dt)
{
    if (now * target < 0) {
        double stop = decel > 0 ? fabs(now) / decel : 0;    /* s to reach 0 */
        if (stop >= dt)
            return now - copysign(decel * dt, now);
        now = 0;
        dt -= stop;
    }
    double rate = fabs(target) < fabs(now) ? decel : accel;
    if (rate <= 0 || fabs(target - now) <= rate * dt)
        return target;
    return now + copysign(rate * dt, target - now);
}

#endif /* COMMAND_H */
