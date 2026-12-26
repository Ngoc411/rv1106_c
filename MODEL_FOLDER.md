# Adding a model for the MLP runner (`run_policy_mlp.py`)

What goes into a model folder, where it goes on the RV1106, the type of each file, and the commands to copy, check and run it.
This covers the MLP runner only. The GRU runner (`run_policy_gru.py`) reads a `run_config.json` instead: see `AGENTS.md`, section 1 A.

## 1. Where it goes

On the board, one folder per model, in `models/`:

```
/opt/lumi/highlv/src/rv1106/models/<FOLDER>/        (the same place as /userdata/highlv/src/rv1106/models/<FOLDER>/)
```

- **Folder name:** what the model is, then the export date, for example `wm6_4000_motion_rknn_20261201`. Letters, digits and `_` only.
- **How the runner finds it:** `--model models/<FOLDER>` (from `/opt/lumi/highlv/src/rv1106`) reads `models/<FOLDER>/policy.json`.

## 2. What is in the folder

| File | Needed | Type | What it is |
|---|---|---|---|
| `policy.json` | yes | JSON text (UTF-8, no comments) | Everything the runner needs to know about the model (section 3). |
| `<NAME>.rknn` | yes | binary, RKNN model for the RV1106 NPU | The policy. Exactly 1 input of *frame × history* values and 1 output of *number of actions* values, both **int16**. Any name: `policy.json` gives it. |
| `host_normalization.json` | only if `policy.json` names it in `"normalizer"` | JSON text | `"mean"` and `"denominator"` (or `"divisor"`): each a list of *frame × history* numbers, or one row `[[...]]`. Every denominator must be > 0. The runner computes `(obs - mean) / denominator`. Leave it out (and set `"normalizer": null`) if the model normalizes inside. |
| `DEPLOYMENT.md` or `README.md` | no, but keep it | text | The trainer's notes: obs, pose, command ranges, how it was tested. |
| anything else | no | any | Ignored by the runner (`export_report.json`, `io_examples.npz`, …). |

`run_config.json` is not used by this runner. It is read only by the old runner (`legacy/run_policy_mlp.py`) and the GRU runner.

Example, the WM6 folder on the board:

```
models/wm6_4000_motion_rknn_20261201/
    policy.json
    WM6_4000_CUNFITTED_TWO_WHEEL_MOTION_DFP16.rknn     input int16 [1, 96], output int16 [1, 2]
    host_normalization.json                          mean / denominator: 96 values each
    DEPLOYMENT.md
    run_config.json, export_report.json, ...         not used by run_policy_mlp.py
```

An LQR controller (no NPU) has a `config.json` in place of the `.rknn`, and `"policy": {"type": "lqr", "path": "config.json"}`. See `lqr_fine_p55_20261203/`.

## 3. `policy.json`

Copy one from a model with the same obs, then change the values. This is the WM6 one, as it is on the board:

```json
{
  "about": "WM6-4000: two wheels, forward/back/turn on live vx, wz (command.py / command_web.py); legs hold hip 154.40 / knee 12.28 deg. DEPLOYMENT.md",
  "rate_hz": 100,
  "policy": {"type": "rknn", "path": "WM6_4000_CUNFITTED_TWO_WHEEL_MOTION_DFP16.rknn"},
  "obs": {
    "terms": [
      "base_ang_vel",
      "projected_gravity",
      {"name": "joint_pos", "ref": {"hip_rad": 2.6978554949888585, "knee_rad": 0.19213197419585376}},
      "joint_vel",
      "odom_x_since_stop",
      "odom_v",
      "yaw_error_sin_cos",
      "last_action",
      "velocity_command"
    ],
    "history": 4,
    "frame_major": true,
    "newest_first": true,
    "normalizer": "host_normalization.json",
    "pre_scale": null
  },
  "commands": {"vx_range": [-1.0, 1.0], "wz_range": [-1.0, 1.0]},
  "default_pose": {"hip_deg": 154.40185546875, "knee_deg": 12.28271484375},
  "actions": [
    {"joint": "left_wheel", "scale": 60.0},
    {"joint": "right_wheel", "scale": 60.0}
  ],
  "action_clip": 1.0,
  "action_filter_hz": null,
  "gains": {"hip": [20000, 120], "knee": [40000, 100], "wheel": [3, 42]}
}
```

Its frame is 3 + 3 + 4 + 6 + 1 + 1 + 2 + 2 + 2 = 24 values; × `history` 4 = 96, the `.rknn` input size.

| Key | Needed | Type | Meaning |
|---|---|---|---|
| `about` | no | string | Free text, printed at the start and written in the log. |
| `rate_hz` | yes | number | The policy rate the model was trained at (100, or 200). |
| `policy` | yes | `{"type": "rknn", "path": "FILE.rknn"}` | The model file, relative to the folder. `"lqr"` for an LQR `config.json`. `"npu_multi"`: a split GRU folder for `run_policy_gru_npu` (section 4.5). CPU only: `"alternate"`, `"selector"` and `"selector_min_pitch_deg"` add a second actor and the first-tick selector (recovery20, section 4.3). |
| `obs.terms` | yes | list | The frame, in order. A term is a name, or `{"name": ..., <params>}` when it takes params (section 4). |
| `obs.context` | no (C runners only) | list | Terms appended **once after the history**, not stacked per frame: the model input is `frame × history + context`. Same term syntax as `obs.terms`. Used by the height models: `[{"name": "height_input", ...}]` (section 4.1). The normalizer covers these values too. |
| `obs.history` | no, default `1` | integer | How many frames the model sees. |
| `obs.layout` | no, default `null` (C runners only) | `null`, `"compact132"` or `"knee109"` | `"compact132"`: the stand132 / trial02 models (section 4.2), history 6. `"knee109"`: the pose100 2499 / stand 1499 6-act / recovery20 models (section 4.3), history 4. The terms must be the 25-value RBR1 frame then `last_knee_filtered`, frame-major, newest first, with a normalizer (`null` for `npu_multi`). |
| `obs.odom_gate` | no (C runners only) | `{"enable_max_tilt_deg", "enable_rate_rad_s", "enable_ticks", "keep_max_tilt_deg", "keep_rate_rad_s", "slew_s"}` | Recovery models: odometry columns read `[0, 0, 0, 1]` until the body has been level and still for `enable_ticks`, then rebase and fade in over `slew_s`; off again (whole history masked) past the keep limits (section 4.3). |
| `obs.frame_major` | no, default `false` | `true` / `false` | `true`: whole frames one after the other. `false`: term-major, each term's history together (Isaac Lab). |
| `obs.newest_first` | no, default `false` | `true` / `false` | Order of the frames in the stack. |
| `obs.normalizer` | no, default `null` | file name or `null` | `host_normalization.json` (section 2); `null` = the model normalizes itself. |
| `obs.pre_scale` | no, default `null` | `null` or list | One divisor per frame value, applied before the normalizer. Only old models use it. |
| `obs.integrate_dt` | no, default `"fixed"` | `"fixed"` / `"measured"` | Time step for odometry and yaw: `1 / rate_hz`, or the measured time between cycles (the old balance state). |
| `commands` | yes if a term uses commands, otherwise leave it out | `{"vx_range": [lo, hi], "wz_range": [lo, hi]}`, optional `"vx_slew"`, `"wz_slew"` | The trained range of vx (m/s) and wz (rad/s). The Python runner clamps the live command to it. **The C runners do not use it as a limit:** they only print a warning when their limit is above it, and they ignore `vx_slew` / `wz_slew`. Their limits are in section 5.1. |
| `joint_zero` | only for models trained on the new 3D model (from 2026-12-07) | `{"hip_deg": 134.5, "knee_deg": 65.0}` (or `_rad`) | Where the training model's joint zero is, measured from homing. With it, `default_pose` and the leg-angle refs of the obs terms are written as training gives them (section 3.1). Leave it out for models trained before: their angles are from homing. |
| `default_pose` | yes | `{"hip_deg": .., "knee_deg": ..}` (or `_rad`) | The leg pose. The centre of the leg actions; the pose of legs the model does not drive; the start-up angle check; the `move_speed` target. |
| `actions` | yes | list of `{"joint": NAME, "scale": number}`, optional `"scale_neg"`, `"clip"` | The model's outputs, in order. Joints: `left_hip`, `right_hip`, `left_knee`, `right_knee`, `left_wheel`, `right_wheel`. Legs: `default_pose + scale × action` (rad). Wheels: `scale × action` (rad/s), capped at 572 RPM. Legs not listed hold `default_pose`; wheels not listed get 0. C runners only: `scale_neg` is used instead of `scale` when the (filtered) action is negative: the two-slope CAD mapping `q0 + a × (high − q0)` / `q0 + a × (q0 − low)`. C runners only: `"clip": [lo, hi]` clips that action to its own range (before the filter) instead of ±`action_clip`, e.g. the CAD limits in action units. |
| `action_clip` | yes | number or `null` | Each action clipped to ±this; `null` = no clip. |
| `action_filter_hz` | no, default `null` | number or `null` | Low-pass on the command sent to the motors, in Hz; `null` = off. |
| `action_filter_alpha` | no, default `null`; not with `action_filter_hz` | number, list (one per action) or `null` | The same filter, given as trained: `y += alpha × (action − y)` every step, each alpha in (0, 1]. For example `[0.5, 0.5, 0.3, 0.3]` (Isaac `proj_1`: wheels 0.5, hips 0.3). |
| `gains` | yes | `{"hip": [kp, kd], "knee": [kp, kd], "wheel": [kp, kd]}` | Motor gains as trained, integers 0..65535, raw = SI × 1000 (20000 = 20 Nm/rad, 120 = 0.12 Nm·s/rad). Every runner sets them on the ESP32 and reads them back at start; it stops if they do not match. |

- **Angles:** a key ending in `_deg` is in degrees, `_rad` in radians.
- **Strict checks:** an unknown key, an unknown term, a missing file, a normalizer of the wrong size, or an `.rknn` whose sizes or types do not match stops the runner before it sends anything to the motors.

### 3.1 Which frame the leg angles are in (`joint_zero`)

The robot measures every leg angle from **homing**: ESP32 count 0, the pose the motors take at torque on.

- **Models trained before 2026-12-07 (old 3D model):** the training model's joint zero was at homing. Their angles are already from homing, so leave `joint_zero` out.
- **Models trained on the new 3D model (from 2026-12-07):** in that model, homing is at hip −134.5° and knee −65° (both sides). So its joint zero is at hip +134.5°, knee +65° from homing. Add:

  ```json
  "joint_zero": {"hip_deg": 134.5, "knee_deg": 65.0},
  ```

  Then write `default_pose` and the leg-angle refs exactly as training gives them: the `joint_pos` `ref`, and the `ref` of `hip_error` and `knee_error`. The runner adds `joint_zero` to each before using them.

Only absolute leg angles change between the two frames. The obs themselves do not: `joint_pos` is the angle minus its ref, and the odometry is measured from where it was at reset. Leg action scales, velocities and `pitch_error` do not change either.

| The same pose | From homing (old frame) | In the new 3D model | `move_speed` |
|---|---|---|---|
| The 146 mm pose (WHS4, WCR2) | hip 189.140625°, knee 82.6171875° | hip 54.640625°, knee 17.6171875° | `-8608 8608 3760 -3760` |
| The new 3D model's zero | hip 134.5°, knee 65° | hip 0°, knee 0° | `-6121 6121 2958 -2958` |

At start-up the runner prints both: the pose from homing, and the model's own `default_pose` with `joint_zero`. The log header records `joint_zero` too. Check the printed `move_speed` against the pose you expect before the first run.

## 4. Obs terms

The full list, with params: `python3 run_policy_mlp.py --terms` (or `python3 obs_terms.py`).

| Term | Size | Value |
|---|---|---|
| `base_ang_vel` | 3 | gyro, body axes, rad/s |
| `projected_gravity` | 3 | gravity direction in body axes; upright = (0, 0, -1) |
| `projected_gravity_xy` | 2 | its x and y only (Isaac `proj_1`) |
| `pitch_rate` | 1 | gyro y, rad/s |
| `yaw_rate` | 1 | gyro z, rad/s |
| `joint_pos` | 4 | leg angles LH RH LK RK minus `ref` (required: `"default_pose"` or `{"hip_deg", "knee_deg"}`), rad |
| `joint_vel` | 6 | joint velocities LH RH LK RK LW RW, rad/s |
| `last_action` | number of actions | the model's previous action (after the clip, before the filter) |
| `last_action_filtered` | number of actions | the previous action after the action filter: the filter state, what the motors got (Isaac `proj_1`). Needs `action_filter_alpha` or `action_filter_hz`. |
| `odom_x` | 1 | wheel odometry, m, 0 at the start |
| `odom_v` | 1 | wheel odometry speed, m/s |
| `yaw` | 1 | integrated gyro z, rad, 0 at the start |
| `yaw_sin_cos` | 2 | sin, cos of `yaw` |
| `pitch_error`, `hip_error`, `knee_error` | 1 each | pitch / mean hip / mean knee minus `ref` (required: `ref_deg` or `ref_rad`), rad |
| `hip_rate`, `knee_rate` | 1 each | mean hip / knee velocity, rad/s |
| `velocity_command` | 2 | vx (m/s), wz (rad/s); needs `commands` |
| `velocity_command_xyz` | 3 | vx, vy = 0, wz (Isaac Lab order); needs `commands` |
| `height_command` | 1 | a fixed body height, m (param `value` required, `range` optional) |
| `odom_x_since_stop` | 1 | odometry since vx last returned to 0, 0 while moving (WM6); needs `commands` |
| `yaw_error_sin_cos` | 2 | sin, cos of (yaw − commanded yaw) (WM6); needs `commands` |
| `last_wheel_hip_filtered` | 4 | the filter states of actions 0-3 only (wheels L R, hips L R), for six-action models whose frame leaves the knees out (Isaac `KneeTransferAction`). The actions must start `left_wheel right_wheel left_hip right_hip`. Needs an action filter. C runners only. |
| `last_knee_filtered` | 2 | the filter states of actions 4-5 (knees L R). The actions 4 and 5 must be `left_knee right_knee`. Needs an action filter. Last term of `obs.layout` `"compact132"`. C runners only. |
| `height_input` | 1 | live body height: `(slewed_mm − neutral_mm) / scale_mm`. Params: `neutral_mm`, `scale_mm` (required), `range_mm` `[lo, hi]`, `slew_mm_s` (optional, not used: section 5.1). Put it in `obs.context`. C runners only (section 4.1). |

A model that needs a value not in this list: add a term to `obs_terms.py` first (its docstring says how).

### 4.1 Live height command (C runners, `height_input` models)

The height models (`models/rbr1_pose100_6500_height_cpu`, `..._7000_height_cpu`) take a body-height target in mm, 85-110 mm, neutral 100. The obs starts at neutral and slews toward the target at 25 mm/s (0.25 mm per 100 Hz step), as in training (`knee_height_cfg.HeightCommand`).

- **Start:** `--height-mm MM` sets the first target (default: neutral).
- **Gamepad:** hold the D-pad up/down to ramp the target at `HEIGHT_RATE_MM_S`, between `HEIGHT_MIN_MM` and `HEIGHT_MAX_MM` (`inc/config/limits.h`). Linux `ABS_HAT0Y` +1 (D-pad down) raises; `GAMEPAD_SIGN_HEIGHT` in `inc/gamepad.h` flips it.
- The runner prints the target and the slewed height on its status line every second, and logs `obs_height_input`.

### 4.2 The compact132 layout (C runners, stand132 / trial02 models)

`models/rbr1_stand132_1499_cpu` and `models/rbr1_stand132_3499_cpu` (Isaac `CompactActor`, `StandObservation`, `CadActions`; `~/Downloads/DEPLOYMENT_1499_3499.md`) take 132 inputs. The runner keeps 6 frames of 27 values (the 25-value RBR1 frame, then `last_knee_filtered`) and packs them newest first:

| Inputs | Values |
| --- | --- |
| 0-99 | the 4 newest frames, values 0-24 of each |
| 100-107 | the knee pair of the same 4 frames |
| 108-119, 120-131 | frames 5 and 6: values 9-14 (`joint_vel`), 19-22 (`last_wheel_hip_filtered`), the knee pair |

Input 93 (the oldest full frame's cos heading error) is always 0, as in training. The speed reference (`odom_vx − 0.25 × cmd_vx`) and the yaw branch are folded into the model as for the other RBR1 actors.

- **1499:** stand only. It never learned to drive, but the C runners no longer stop the sticks (section 5.1): leave them alone, or start with `--max-speed 0.01`.
- **3499:** forward/back on vx (trained to ±1.75 m/s), wz 0. Start it with `--max-speed 1.75` and do not turn.
- **Actions:** `CadActions` sends a leg action of −1 to the CAD lower limit (the homing zero: 0 counts) and +1 to the upper limit (hip 224.5°, knee 110° from homing). That is far more travel than the older models' ±20-30°.

### 4.3 knee109 models and recovery20 (C runners)

From the handoff READMEs (`pose100_2499_va_recovery20_fp32.zip`, `pose100_stand_1499_6act_fp32.zip`): 109 inputs = the 4 newest 25-value frames (100), their `[LK, RK]` filter states (8), and the height input, always 0 (input 108). Leg actions are clipped to the CAD limits in action units (`clip`), then filtered; hips 25°/action, knees 20°/action.

- `models/rbr1_pose100_2499_cpu`: forward/back/turn, vx ±1.5 m/s, wz ±2 rad/s, ramped 0.5 m/s² / 1.5 rad/s².
- `models/rbr1_pose100_stand_1499_cpu`: stand only (vx = wz = 0).
- `models/rbr1_recovery20_cpu`: get-up from lying. Two actors (`base.f32` = actor 15, `alternate.f32` = actor 11) and `selector.f32` (RBSEL001). On the first tick the runner runs both, and the selector picks the alternate only when gravity x ≤ −sin 40° and its forecast score > 0.1; that actor runs for the rest of the run. `obs.odom_gate` keeps the odometry columns off until the robot is level (≤ 10°, pitch/roll rate < 0.55 rad/s) for 35 ticks. vx = wz = 0. Export: `tools/export_recovery109.py`.

### 4.4 GRU models (`build/run_policy_gru_cpu`)

`models/rbr1_w100_gru256_*_cpu` have the same `policy.json` and knee109 inputs as 4.3, but `policy.f32` starts with `RBR1GRU\1`: an rsl_rl recurrent actor. The weights are a GRU from 109 inputs to 256 hidden (torch.nn.GRU parameter order, gates r z n), then an MLP 256 → 256 → 256 → 128 (ELU) → 6. The full layout is in `src/policy_cpu.c`. The GRU steps once per control tick, and its hidden state starts at zero when the runner starts. Run them with `build/run_policy_gru_cpu --model models/<folder>`; it takes the same options as `run_policy_mlp_cpu`. Each runner refuses the other's models. Inference takes about 3.7 ms per tick on the board, against about 1 ms for the MLPs.

### 4.5 GRU models on the NPU (`build/run_policy_gru_npu`)

`models/rknn/rbr1_oldbody_bigwheel_multiexpert400_motion3500_recovery14600_npu` has `"policy": {"type": "npu_multi", "path": "npu_policy.bin"}`, knee109 inputs and `"normalizer": null` (the backend normalizes). The folder must hold `motion_gates.rknn`, `motion_mlp.rknn`, `recovery_gates.rknn`, `recovery_mlp.rknn`, `selector.rknn` and `npu_policy.bin`; the layout is in `inc/policy_npu.h`. `test_case.bin` is optional.

```sh
build/run_policy_gru_npu --check                 # no motors: loads the networks, replays test_case.bin: PASS / FAIL
build/run_policy_gru_npu --model-test            # timing with the real ESP32 and IMU, no motion
build/run_policy_gru_npu                         # multi-expert: the selector switches between motion and recovery
build/run_policy_gru_npu --expert motion         # only the driving GRU
build/run_policy_gru_npu --expert recovery       # only the get-up GRU (command 0, odometry gate from npu_policy.bin)
```

- `--model FOLDER` picks another folder of this type. The other options are those of `run_policy_gru_switch_cpu`.
- Actions are clipped to ±1 in every mode; the leg `clip` values of `policy.json` have no effect. The gains are those of `policy.json` in every mode.
- One tick takes about 0.8 ms of inference in multi mode and 0.65 ms for one expert. Do not run a camera program with YOLO at the same time: the board has one NPU.

## 5. Commands

**On the PC: copy the folder to the board.** Either way works; the board needs `scp -O`.

```sh
scp -O -r ~/path/to/<FOLDER> root@10.10.61.32:/opt/lumi/highlv/src/rv1106/models/
# or
tar cf - -C ~/path/to <FOLDER> | ssh root@10.10.61.32 'tar xf - -C /opt/lumi/highlv/src/rv1106/models'
```

**On the board: check it.** Neither command moves the robot.

```sh
cd /opt/lumi/highlv/src/rv1106
python3 run_policy_mlp.py --models                                   # every policy.json: OK, or FAIL with the reason
python3 run_policy_mlp.py --model models/<FOLDER> --model-test       # NPU only: tensors, actions, timing, and the move_speed line
python3 tools/check_io_examples.py models/<FOLDER>                   # NPU vs float32 on the folder's io_examples.npz: PASS / FAIL
```

The whole procedure, from a model path to the command that runs it: `MODEL_APPLY_PROTOCOL.md`.

A checkpoint of the Isaac task `Proj1-Balance-RBR1` (`~/Isaac_projects/proj_1`) is exported to a whole folder (`.rknn`, `host_normalization.json`, `policy.json`, test rows) by `tools/export_proj1_rknn.py`. It runs on the PC with rknn-toolkit2 2.3.2; its docstring has the install. Example: `models/rbr1_5200_contacts_motion_rknn_20261207/` and its `README.md`.

```sh
rv1106c_env/bin/python tools/export_proj1_rknn.py ~/Isaac_projects/proj_1/change_logs/<DATE>/<CHANGE>/model/model_<N>.pt models/<FOLDER> <NAME>
```

A folder with an old MLP `run_config.json` and no `policy.json` can get one written from it:

```sh
python3 tools/convert_run_config.py models/<FOLDER>                  # writes models/<FOLDER>/policy.json (--force to overwrite)
```

**On the board: run it.** Support the robot first.

```sh
python3 ESP_link.py ping
python3 ESP_link.py -q torque on
python3 ESP_link.py -q move_speed <the 4 numbers --model-test printed> 0 0 --speed 50    # legs to default_pose, wheels 0
python3 run_policy_mlp.py --model models/<FOLDER>
```

- **Leg pose:** the `move_speed` numbers come from `default_pose` (plus `joint_zero`, if given); `--model-test` prints them on its `leg pose:` line. For hip 154.40°, knee 12.28° from homing they are `-7027 7027 559 -559`.
- **Driving:** the gamepad drives vx / wz for a policy with a command term.
- **Stopping:** press Ctrl+C, or press and release gamepad button 316. The legs hold and the wheels go to 0. With `AUTO_INIT = False` (the setting now), torque stays on: `python3 ESP_link.py -q torque off`.
- **The log:** `log_file/test_<N>.csv`; the runner prints the name at the end.

### 5.1 Limits and settings of the C runners

The C programs take every limit and setting from `inc/config/`, not from the model folder. Build again (`python build.py`) after a change.

| File | What is in it |
| --- | --- |
| `limits.h` | top speed, turning speed, acceleration, height range, wheel rpm: driving, following |
| `runner.h` | default models, start-up checks, UDP port and timeout |
| `follow.h` | follow PIDs, dead zone, filters, timeouts |
| `camera.h` | camera device, camera fit, tracker, preview |
| `robot.h` | wheel radius, gears, leg measurements |

`--max-speed M/S` works in every `run_policy_*` program and replaces the top speed of `limits.h` for that run, higher or lower.

Still from the model folder, because the network was trained with them: action `scale`, `clip` and `action_clip`, `gains`, `default_pose`, the action filter.

### 5.2 IMU calibration of the C runners

| Value | When | Where |
| --- | --- | --- |
| gyro bias (3 axes) | measured at every start, then corrected slowly while running | RAM |
| first roll and pitch, yaw = 0 | every start, from the accelerometer | RAM |
| accel bias and scale | once: `mpu9265 accel_cal` | flash |
| how the IMU sits in the robot (level pose) | once, and after the IMU was moved: `mpu9265 level_cal` | flash |
| gyro scale | once, optional: `mpu9265 gyro_scale_cal` | flash |
| spare gyro bias | once: `mpu9265 gyro_cal` | flash |
| filter time constants, stillness limits | constants | `inc/mpu9265.h` |

The flash file is `/root/rv1106_c/imu_calib.txt`, with a CRC. Only the calibration commands write it. No file: the defaults in `src/imu_calib.c` are used. Damaged file: the program does not start.

Keep the robot still at every start, about 2.5 s. If it moves, the program measures again, for up to 8 s; after that it uses the spare gyro bias and prints a WARNING.

Order, with no policy running: `accel_cal` (robot on each of its 6 sides), then `level_cal`, then `gyro_cal`. `build/mpu9265 calib` shows the saved values.
