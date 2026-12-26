/* ---- one network that drives and gets up: drive_task.FilteredCommand, tick by tick ---- */
static void drive_command(switch_policy *s, const float *f)
{
    const drive_params *d = &s->d; const float *h = s->t[1].hist; int on = s->enabled; float n = rootf(h[3] * h[3] + h[4] * h[4]), stick[2], roll_v = 0;
    s->open_ticks = on ? s->open_ticks + 1 : 0; s->shut = on ? 0 : s->shut + 1;
    int trip = !s->hold && (n > d->trip_sin || s->shut >= (int)d->shut_ticks), again = s->hold && s->coasted && n > d->trip_sin;
    if (trip) { s->hold = 1; s->changes++; }
    if (trip || again) { s->coasted = s->let_go = 0; s->cmd[0] = s->cmd[1] = 0; }
    int roll = s->hold && !s->coasted && s->open_ticks >= 26;          /* standing again: start from the present speed, not with a hard brake */
    if (roll) { roll_v = h[16] * d->odom_to_real; s->cmd[0] = absf(roll_v) > d->min_coast ? clampf(roll_v, -d->vx_max, d->vx_max) : 0; s->coasted = 1; }
    if (s->hold && s->coasted && absf(f[23]) < d->release_stick && absf(f[24]) < d->release_stick) s->let_go = 1;
    if (s->hold && s->coasted && !roll && absf(s->cmd[0]) < 1e-6f && absf(s->cmd[1]) < 1e-6f && s->open_ticks >= (int)d->calm_ticks && s->let_go) s->hold = 0;
    stick[0] = s->hold ? 0 : clampf(f[23], -d->vx_max, d->vx_max); stick[1] = s->hold ? 0 : clampf(f[24], -d->wz_max, d->wz_max);
    float fast = absf(s->cmd[0]) > absf(stick[0]) ? absf(s->cmd[0]) : absf(stick[0]); if (d->centri > 0 && fast * absf(stick[1]) > d->centri) stick[1] = clampf(stick[1], -d->centri / fast, d->centri / fast);  /* as in training */
    if (!roll) { float vs = s->hold ? d->coast_step : d->vx_step; s->cmd[0] += clampf(stick[0] - s->cmd[0], -vs, vs); s->cmd[1] += clampf(stick[1] - s->cmd[1], -d->wz_step, d->wz_step); }
}
static void drive_step(switch_policy *s, const float *obs, float *action)
{
    const float *f = obs; float o[25], in[109], a[8]; switch_track *r = &s->t[1];
    float mag = rootf(1 - f[3] * f[3] - f[4] * f[4]), guess = s->gz + DT * (f[3] * f[1] - f[4] * f[0]); s->gz = guess > 0 ? mag : -mag;
    if (s->started) drive_command(s, f);
    s->started = 1;
    float up = -s->gz, w = rootf(f[0] * f[0] + f[1] * f[1]);
    int before = gate(s, up, w, s->d.gate_deg, s->d.gate_ticks, s->d.gate_rate); s->weight = s->enabled ? clampf(s->weight + DT / 0.25f, 0, 1) : 0;
    r->ready = r->ready && before && s->enabled; r->cready = r->cready && s->enabled; if (!s->enabled) r->angle = r->yaw = r->desired = 0;
    track(r, f, s->gz, s->p.wheel_radius, s->cmd[0], s->cmd[1], o); o[16] = s->p.wheel_radius * (0.5f * (f[13] + f[14]) + f[1] - 0.5f * (f[9] + f[10]) + 0.5f * (f[11] + f[12])); for (int i = 15; i < 18; i++) o[i] *= s->weight; o[18] = 1 + s->weight * (o[18] - 1); push(r, o);
    if (!s->enabled) for (int k = 0; k < 4; k++) { float *h = r->hist + 25 * k; h[15] = h[16] = h[17] = 0; h[18] = 1; }
    memcpy(in, r->hist, 100 * sizeof(float)); memcpy(in + 100, obs + 100, 9 * sizeof(float)); in[108] = 0; memcpy(s->in, in, sizeof in); gru_step(&s->net[0], in, a);
    for (unsigned i = 0; i < s->net[0].act; i++) action[i] = clampf(a[i], -1, 1);
}
