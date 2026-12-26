#!/usr/bin/env python3
"""
PC only (not the board). Export a checkpoint of the Isaac Lab task Proj1-Balance-RBR1
(~/Isaac_projects/proj_1: WheelMotionActor, 4 frames x 25 features -> [wheelL, wheelR, hipL, hipR]) to a
model folder for run_policy_mlp.py: an int16 .rknn with host normalization, and its policy.json.

Needs rknn-toolkit2 2.3.2 (the version of the board's other .rknn files), once, in ~/rv1106_c/rv1106c_env
(Python 3.12; the same env has ziglang for build.py):
    uv pip install --python rv1106c_env/bin/python rknn-toolkit2==2.3.2 "onnx==1.16.1" "setuptools<70" \\
        "torch==2.4.0+cpu" "numpy==1.26.4" ruamel.yaml \\
        --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
(onnx 1.16.1: newer onnx has no onnx.mapping, which the toolkit uses; setuptools < 70: it needs pkg_resources)
Then:
    rv1106c_env/bin/python tools/export_proj1_rknn.py CHANGE_FOLDER/model/model_5200.pt OUT_FOLDER NAME
(e.g. NAME rbr1_5200_contacts_dfp16). The PC simulator does not run the board's runtime: check the folder on the
board too (README.md of models/rbr1_5200_contacts_motion_rknn_20261207: the NPU vs float32 check).
CHANGE_FOLDER (the training's change_logs/<date>/change_<NN>_<HHMM>/) must have params/env.yaml and
params/agent.yaml: the pose, scales, filter and actor settings are read from them, and the script stops
if the actor is not the one folded here.

History order: the robot (policy.json "newest_first": true) feeds the frames newest first. proj_1 checkpoints from
change 22 on (key "obs_layout" = "frames_oldest_first", env.yaml with one policy term per feature and Isaac Lab's
history_length 4, history_order "time") hold them oldest first; their normalizer statistics and first-layer columns
are reordered to newest first here, so the .rknn, host_normalization.json and policy.json are the same as before.

OUT_FOLDER gets:
    NAME.rknn                 input "obs" int16 [1, 100] (normalized history), output "action" int16 [1, 4],
                              dynamic fixed point (w16a16i_dfp, as the board's other *_dfp16 models)
    NAME.onnx                 the float model the .rknn was built from (same input and output)
    host_normalization.json   mean, denominator (= std + 0.01, RSL-RL EmpiricalNormalization): 100 each
    policy.json               for run_policy_mlp.py (joint_zero of the 2026-12-06/07 3D model)
    io_examples.npz           raw / normalized / fp32_action rows (a test set) for the board check
    export_report.json        settings, folding error, int16 simulator error

The model on the NPU takes z = (x - mean) / (std + 0.01), the history normalized on the host. The actor's
own arithmetic is folded into plain layers (float64, then float32), so no NPU tensor holds raw values with
very different ranges (int16 has one scale per tensor):
    drive MLP input   norm(x with odom_vx - 0.25 command_vx) = z with
                      z_ov - 0.25 d_cmd / d_ov z_cmd - 0.25 m_cmd / d_ov    -> folded into its first layer
    common wheel      c = mean(drive[0:2])                                  -> folded into the last layer
    yaw               d = -k0 sin_heading - k1 (gyro_z - cmd_wz) + turn_ff cmd_wz + 0.1 r(z[0:25]);
                      its linear part, on x = z d + m of the newest frame, is a linear map of z[0:25]
    output            [c - d, c + d, hipL, hipR] = one linear layer on [drive hidden 128, yaw hidden 32, z[0:25]]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FRAME, FRAMES = 25, 4
CONTEXT, N_ACT = 0, 4           # set per checkpoint by configure(): height context 0/1 (compact: 32), actions 4/6
COMPACT = False                 # CompactActor + StandObservation: 132 inputs (obs layout compact132)
KNEE109 = False                 # StandingSixActor + KneeHistoryObservation: 109 inputs (obs layout knee109)
N_OBS = FRAME * FRAMES + CONTEXT
STACKED = FRAME * FRAMES        # the history part of the input; obs.context values follow it
FEATURES = ("gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s", "gravity_x", "gravity_y",
            "hipL_error_rad", "hipR_error_rad", "kneeL_error_rad", "kneeR_error_rad",
            "hipL_feedback_rad_s", "hipR_feedback_rad_s", "kneeL_feedback_rad_s", "kneeR_feedback_rad_s",
            "wheelL_feedback_rad_s", "wheelR_feedback_rad_s", "odom_x_since_stop_m", "odom_vx_m_s",
            "sin_heading_error", "cos_heading_error", "previous_action_wheelL", "previous_action_wheelR",
            "previous_action_hipL", "previous_action_hipR", "command_vx_m_s", "command_wz_rad_s")
GYRO_Z, GRAV_X, ODOM_VX, SIN_HEADING, CMD_VX, CMD_WZ = (FEATURES.index(n) for n in (
    "gyro_z_rad_s", "gravity_x", "odom_vx_m_s", "sin_heading_error", "command_vx_m_s", "command_wz_rad_s"))
EPS = 0.01                      # RSL-RL EmpiricalNormalization: (x - mean) / (std + eps)
ACTOR_MODULE = "proj_1.tasks.balance.agents.wheel_motion_actor:"
ACTOR_CLASSES = {                 # class -> (context inputs after the history, actions)
    "WheelMotionActor": (0, 4),             # [wheelL, wheelR, hipL, hipR]
    "KneeMotionActor": (0, 6),              # + [kneeL, kneeR]
    "HeightKneeMotionActor": (1, 6),        # + the height input appended after the 4 frames
}
ACTION_CLASSES = ("proj_1.tasks.balance.mdp.actions:WheelHipAction",
                  "proj_1.tasks.balance.mdp.knee_transfer:KneeTransferAction")
# stand132 / trial02 (DEPLOYMENT_1499_3499.md): CompactActor = the six-action actor with the yaw and speed-reference
# branches on 132 inputs: 4 full frames (100; speed reference on these), 4 knee pairs (8), 2 older 12-value records
# (24), the last 32 passed through like context. CadActions: q = q0 + filtered * (high - q0 | q0 - low).
COMPACT_ACTOR = "terrain_six_ramp.task:CompactActor"
COMPACT_OBS = "task:StandObservation"
CAD_ACTION = "task:CadActions"
COMPACT_EXTRA, COMPACT_FRAMES, COMPACT_ZERO = 32, 6, 3 * 25 + 18   # input 93: oldest full frame's cos heading = 0
# pose100 2499 (README of pose100_2499_va_recovery20_fp32): 4 x 25, the 4 frames' [LK, RK] filter states (8), the
# height input (always 0); FullCadAction: legs center + scale x filtered, the clipped action range = the CAD limits
KNEE109_ACTOR = "task:StandingSixActor"
KNEE109_OBS = "task:KneeHistoryObservation"
KNEE109_ACTION = "task:FullCadAction"
KNEE109_EXTRA = 9
CAD_LOWER = {"hip": -2.347, "knee": -1.134}      # rad, the README's CAD limits (recovery20 env.yaml target_lower_rad)
CAD_UPPER = {"hip": 1.570, "knee": 0.785}
HEIGHT_FUNC = "proj_1.tasks.balance.knee_height_cfg:height_input"
HEIGHT_NEUTRAL_MM = 100.0         # knee_height_cfg.height_reward: belly height - 0.1 m - offset
OBS_TERM = "onboard_estimate"     # changes 1-21: one observation term, frames newest first
OBS_TERMS = ["imu_gyro", "imu_gravity", "leg_pos", "leg_vel", "wheel_vel", "odom_x", "odom_vx", "heading_error",
             "last_action", "command"]  # change 22 on: one term per feature (FEATURES order), frames oldest first
OBS_LAYOUT_OLDEST_FIRST = "frames_oldest_first"
JOINT_ZERO_DEG = {"hip_deg": 134.5, "knee_deg": 65.0}     # homing in the 2026-12-06/07 3D model (MODEL_FOLDER.md 3.1)
INPUT_RANGE = 31.0              # calibration covers |z| <= this on every input; dfp rounds the range up to a power
                                # of 2: +-32, one int16 step ~0.001
QUANT = "w16a16i_dfp"           # int16, dynamic fixed point (power-of-2 scales, zero point 0). NOT "w16a16i" (affine
                                # int16): the board's librknnmrt 1.6.0 gives wrong outputs for it, whatever the graph
                                # (checked on the NPU 2026-12-07: all actions saturated); the simulator does not show it


# ---- the training's settings -------------------------------------------------------------------

def read_yaml(path):
    from ruamel.yaml import YAML
    yaml = YAML(typ="safe", pure=True)

    def any_python(constructor, suffix, node):          # !!python/tuple and friends -> plain lists / values
        if hasattr(node.value, "__iter__") and not isinstance(node.value, str):
            if node.value and isinstance(node.value[0], tuple):
                return constructor.construct_mapping(node, deep=True)
            return constructor.construct_sequence(node, deep=True)
        return constructor.construct_scalar(node)
    yaml.constructor.add_multi_constructor("tag:yaml.org,2002:python/", any_python)
    with open(path) as f:
        return yaml.load(f)


def find(tree, key):
    """the first value of `key` anywhere in the nested dicts / lists"""
    if isinstance(tree, dict):
        if key in tree:
            return tree[key]
        tree = list(tree.values())
    if isinstance(tree, list):
        for v in tree:
            r = find(v, key)
            if r is not None:
                return r
    return None


def configure(context, n_act, compact=False, knee109=False):
    """the input / output sizes of this checkpoint's actor (module globals used by the classes below)"""
    global CONTEXT, N_ACT, N_OBS, COMPACT, KNEE109
    CONTEXT, N_ACT, COMPACT, KNEE109 = context, n_act, compact, knee109
    N_OBS = STACKED + CONTEXT


def yaml_file(change_dir, name):
    """params/NAME (a training change folder) or NAME (a handoff folder with the yaml next to the .pt)"""
    path = os.path.join(change_dir, "params", name)
    return path if os.path.exists(path) else os.path.join(change_dir, name)


def training_settings(change_dir):
    env = read_yaml(yaml_file(change_dir, "env.yaml"))
    agent = read_yaml(yaml_file(change_dir, "agent.yaml"))
    actor = agent["actor"]
    act = env["actions"]["wheel_hip"]
    obs = env["observations"]["policy"]
    obs_terms = [k for k, v in obs.items() if isinstance(v, dict) and "func" in v]
    height_term = obs_terms[1:] == ["height_offset"] and obs["height_offset"].get("func") == HEIGHT_FUNC
    if height_term:
        obs_terms = obs_terms[:1]
    newest_first = obs_terms == ["onboard"]                 # changes 1-21
    onboard = obs if newest_first else env.get("onboard", {})
    pose = env["scene"]["robot"]["init_state"]["joint_pos"]
    s = {
        "actor_class": actor["class_name"], "hidden_dims": list(actor["hidden_dims"]),
        "activation": actor["activation"], "frames": actor["frames"],
        "speed_reference_gain": float(actor["speed_reference_gain"]),
        "yaw_hidden_dims": list(actor["yaw_hidden_dims"]), "yaw_residual_scale": float(actor["yaw_residual_scale"]),
        "obs_terms": obs_terms,
        "obs_func": find(obs, "func"),
        "history_length": obs.get("history_length"),
        "history_order": obs.get("history_order"),
        "newest_first": newest_first,
        "wheel_joints": list(act["wheel_joint_names"]), "hip_joints": list(act["hip_joint_names"]),
        "leg_joints": list(act["leg_joint_names"]), "leg_servo_targets": [float(v) for v in act["leg_servo_targets"]],
        "wheel_scale": float(act["scale"]), "hip_scale": float(act["hip_scale"]),
        "wheel_filter_alpha": float(act["wheel_filter_alpha"]), "hip_filter_alpha": float(act["hip_filter_alpha"]),
        "pose_hip": float(pose[".*_hip_joint"]), "pose_knee": float(pose[".*_knee_joint"]),
        "max_vx": float(find(env["commands"], "max_vx")), "max_wz": float(find(env["commands"], "max_wz")),
        "odometry_wheel_radius": float(find(onboard, "odometry_wheel_radius")),
        "obs_frames": int(find(obs, "frames") if newest_first else obs.get("history_length")),
        "decimation": env["decimation"], "sim_dt": float(env["sim"]["dt"]),
        "action_class": act.get("class_type"), "height_term": height_term,
    }
    name = s["actor_class"][len(ACTOR_MODULE):] if s["actor_class"].startswith(ACTOR_MODULE) else None
    t = s["leg_servo_targets"]
    problems = []
    s["compact"] = s["actor_class"] == COMPACT_ACTOR
    s["knee109"] = s["actor_class"] == KNEE109_ACTOR
    if s["compact"]:
        compact_settings(s, env, act, obs, problems)
    elif s["knee109"]:
        knee109_settings(s, env, act, obs, problems)
    elif name not in ACTOR_CLASSES:
        problems.append("actor %s (this script folds %s)" % (s["actor_class"], ", ".join(ACTOR_CLASSES)))
        s["context"], s["n_actions"] = 0, 4
    else:
        s["context"], s["n_actions"] = ACTOR_CLASSES[name]
    if s["compact"] or s["knee109"]:
        pass
    elif s["action_class"] not in ACTION_CLASSES:
        problems.append("action %s (supported: %s)" % (s["action_class"], ", ".join(ACTION_CLASSES)))
    if s["compact"] or s["knee109"]:
        pass
    elif s["n_actions"] == 6:
        # KneeTransferAction: knees = servo target + knee_range_deg x EMA(knee_alpha) of the clipped action;
        # without a teacher (student_only) and with the knee range fully open
        if s["action_class"] != ACTION_CLASSES[1]:
            problems.append("six actions need %s" % ACTION_CLASSES[1])
        else:
            if not act.get("student_only"):
                problems.append("KneeTransferAction student_only is false (a teacher blends the actions)")
            if act.get("knee_ramp_updates", 0):
                problems.append("KneeTransferAction knee_ramp_updates %s (a ramping knee range)" % act["knee_ramp_updates"])
            s["knee_scale"] = math.radians(float(act["knee_range_deg"]))
            s["knee_filter_alpha"] = float(act["knee_alpha"])
    elif s["action_class"] == ACTION_CLASSES[1]:
        problems.append("KneeTransferAction with a four-action actor")
    if not s["compact"] and not s["knee109"] and s["context"] != (1 if height_term else 0):
        problems.append("actor context %d but height obs term %s" % (s["context"], height_term))
    if s["knee109"] and not height_term:
        problems.append("knee109: no height_offset obs term (input 108)")
    if height_term and not s["knee109"]:
        h = env["commands"]["height"]
        lo = -float(h["max_offset_m"]) if h.get("min_offset_m") is None else float(h["min_offset_m"])
        s["height"] = {"neutral_mm": HEIGHT_NEUTRAL_MM, "scale_mm": 1000 * float(h["input_scale_m"]),
                       "range_mm": [HEIGHT_NEUTRAL_MM + 1000 * lo, HEIGHT_NEUTRAL_MM + 1000 * float(h["max_offset_m"])],
                       "slew_mm_s": 1000 * float(h["slew_m_s"])}
        s["height"] = {k: (round(v, 9) if isinstance(v, float) else [round(x, 9) for x in v])
                       for k, v in s["height"].items()}
    if s["hidden_dims"] not in ([256, 256, 128], [512, 256, 128]) or \
            s["yaw_hidden_dims"] not in ([64, 32], [128, 64]) or s["activation"] != "elu":
        problems.append("actor layers %s / %s %s" % (s["hidden_dims"], s["yaw_hidden_dims"], s["activation"]))
    if s["frames"] != FRAMES or s["obs_frames"] != (COMPACT_FRAMES if s["compact"] else FRAMES) or \
            s["obs_terms"] not in (["onboard"], OBS_TERMS):
        problems.append("obs: frames %s / %s, terms %s" % (s["frames"], s["obs_frames"], s["obs_terms"]))
    if s["knee109"] and (s["obs_func"] != KNEE109_OBS or s["history_length"] not in (None, 0, 1)):
        problems.append("obs term %s, history_length %s (knee109: %s)" % (s["obs_func"], s["history_length"],
                                                                          KNEE109_OBS))
    if s["compact"] and (s["obs_func"] != COMPACT_OBS or s["history_length"] not in (None, 0, 1)):
        problems.append("obs term %s, history_length %s (compact: %s)" % (s["obs_func"], s["history_length"],
                                                                           COMPACT_OBS))
    if newest_first and not s["compact"] and not s["knee109"] and (OBS_TERM not in str(s["obs_func"]) or
                                              s["history_length"] not in (None, 0, 1)):
        problems.append("obs term %s, history_length %s" % (s["obs_func"], s["history_length"]))
    if not newest_first and s["history_order"] != "time":
        problems.append("obs history_order %s (whole frames expected: time)" % s["history_order"])
    if s["wheel_joints"] != ["left_wheel_joint", "right_wheel_joint"] or \
            s["hip_joints"] != ["left_hip_joint", "right_hip_joint"] or \
            s["leg_joints"] != ["left_hip_joint", "right_hip_joint", "left_knee_joint", "right_knee_joint"]:
        problems.append("joints %s %s %s" % (s["wheel_joints"], s["hip_joints"], s["leg_joints"]))
    if t[0] != t[1] or t[2] != t[3]:
        problems.append("left / right servo targets differ: %s" % t)
    if abs(s["decimation"] * s["sim_dt"] - 0.01) > 1e-12:
        problems.append("policy dt %s (100 Hz expected)" % (s["decimation"] * s["sim_dt"]))
    if s["odometry_wheel_radius"] != 0.0355:
        problems.append("odometry wheel radius %s (robot.py WHEEL_RADIUS 0.0355)" % s["odometry_wheel_radius"])
    if problems:
        sys.exit("not the actor / task this script exports:\n  " + "\n  ".join(problems))
    return s


def knee109_settings(s, env, act, obs, problems):
    """StandingSixActor / KneeHistoryObservation / FullCadAction (README of pose100_2499_va_recovery20_fp32)"""
    s["context"], s["n_actions"] = KNEE109_EXTRA, 6
    if s["action_class"] != KNEE109_ACTION:
        problems.append("knee109 actor with action %s (supported: %s)" % (s["action_class"], KNEE109_ACTION))
        return
    t = s["leg_servo_targets"]
    s["knee_scale"] = math.radians(float(act["knee_range_deg"]))
    s["knee_filter_alpha"] = s["hip_filter_alpha"]
    # clip before the filter: wheels +-1, each leg [(cad_min - center) / scale, (cad_max - center) / scale]
    s["hip_clip"] = [(CAD_LOWER["hip"] - t[0]) / s["hip_scale"], (CAD_UPPER["hip"] - t[0]) / s["hip_scale"]]
    s["knee_clip"] = [(CAD_LOWER["knee"] - t[2]) / s["knee_scale"], (CAD_UPPER["knee"] - t[2]) / s["knee_scale"]]
    ramp = [float(v) for v in find(env["commands"], "ramp_per_step")]
    s["vx_slew"], s["wz_slew"] = (r / (s["decimation"] * s["sim_dt"]) for r in ramp)
    if find(obs, "action_name") != "wheel_hip" or int(find(obs, "frames")) != FRAMES:
        problems.append("KneeHistoryObservation settings differ from the README")


def compact_settings(s, env, act, obs, problems):
    """CompactActor / StandObservation / CadActions (DEPLOYMENT_1499_3499.md)"""
    s["context"], s["n_actions"] = COMPACT_EXTRA, 6
    if s["action_class"] != CAD_ACTION:
        problems.append("compact actor with action %s (supported: %s)" % (s["action_class"], CAD_ACTION))
        return
    for key in ("knee_offset_range", "knee_offset_side"):
        if float(act.get(key, 0.0)) != 0.0:
            problems.append("CadActions %s %s (only 0 is documented)" % (key, act[key]))
    lo, hi, t = [float(v) for v in act["lower"]], [float(v) for v in act["upper"]], s["leg_servo_targets"]
    if lo[0] != lo[1] or lo[2] != lo[3] or hi[0] != hi[1] or hi[2] != hi[3]:
        problems.append("CadActions left / right limits differ: %s %s" % (lo, hi))
    if not all(lo[i] < t[i] < hi[i] for i in range(4)):
        problems.append("CadActions servo targets %s outside %s..%s" % (t, lo, hi))
    # q_target = q0 + a * (high - q0) for a >= 0, q0 + a * (q0 - low) otherwise; knees filtered with the hip alpha
    s["cad_lower"], s["cad_upper"] = lo, hi
    s["hip_scale_pos"], s["hip_scale_neg"] = hi[0] - t[0], t[0] - lo[0]
    s["knee_scale_pos"], s["knee_scale_neg"] = hi[2] - t[2], t[2] - lo[2]
    s["knee_filter_alpha"] = s["hip_filter_alpha"]
    ramp = [float(v) for v in find(env["commands"], "ramp_per_step")]
    s["vx_slew"], s["wz_slew"] = (r / (s["decimation"] * s["sim_dt"]) for r in ramp)
    s["obs_frames"] = int(find(obs, "frames"))
    if find(obs, "action_name") != "wheel_hip" or list(find(obs, "joint_feedback_delay_steps") or []) != [1, 2]:
        problems.append("StandObservation settings differ from DEPLOYMENT_1499_3499.md")


def newest_first(sd):
    """the actor state dict with the frames of the normalizer statistics and the drive MLP's first-layer columns
    reversed: a checkpoint trained on the history oldest first, for the robot's newest-first input"""
    out = dict(sd)
    for k in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std", "mlp.0.weight"):
        v = out[k]
        stacked = v[..., :STACKED].reshape(*v.shape[:-1], FRAMES, FRAME).flip(-2).reshape(*v.shape[:-1], STACKED)
        out[k] = torch.cat((stacked, v[..., STACKED:]), -1)
    return out


# ---- the original actor (raw history -> mean actions), as _ExportedWheelMotionActor ---------------

def mlp(sd, prefix, dims):
    layers = []
    for i in range(len(dims) - 1):
        lin = nn.Linear(dims[i], dims[i + 1])
        lin.weight.data = sd["%s.%d.weight" % (prefix, 2 * i)].float().clone()
        lin.bias.data = sd["%s.%d.bias" % (prefix, 2 * i)].float().clone()
        layers.append(lin)
        if i < len(dims) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class Original(nn.Module):
    def __init__(self, sd, s):
        super().__init__()
        self.mean = sd["obs_normalizer._mean"].float().clone()
        self.std = sd["obs_normalizer._std"].float().clone()
        self.drive = mlp(sd, "mlp", [N_OBS] + s["hidden_dims"] + [N_ACT])
        self.residual = mlp(sd, "yaw.residual", [FRAME] + s["yaw_hidden_dims"] + [1])
        self.gains = F.softplus(sd["yaw.raw_gains"].float())
        self.turn_ff = sd["yaw.turn_ff"].float()
        self.gain, self.res_scale = s["speed_reference_gain"], s["yaw_residual_scale"]

    def norm(self, x):
        return (x - self.mean) / (self.std + EPS)

    def forward(self, x):
        h = x[:, :STACKED].reshape(-1, FRAMES, FRAME).clone()
        h[:, :, ODOM_VX] = h[:, :, ODOM_VX] - self.gain * h[:, :, CMD_VX]
        drive = self.drive(self.norm(torch.cat((h.reshape(-1, STACKED), x[:, STACKED:]), 1)))
        common = drive[:, :2].mean(-1, keepdim=True)
        n = x[:, :FRAME]
        wz = n[:, CMD_WZ]
        fb = -self.gains[0] * n[:, SIN_HEADING] - self.gains[1] * (n[:, GYRO_Z] - wz) + self.turn_ff * wz
        d = fb.unsqueeze(-1) + self.res_scale * self.residual(self.norm(x)[:, :FRAME])
        return torch.cat((common - d, common + d, drive[:, 2:]), -1)


# ---- the folded model (normalized history -> mean actions) ---------------------------------------

class Folded(nn.Module):
    def __init__(self, sd, s):
        super().__init__()
        f64 = {k: v.double() for k, v in sd.items() if v.dtype.is_floating_point}
        m = f64["obs_normalizer._mean"][0]
        d = f64["obs_normalizer._std"][0] + EPS
        g = s["speed_reference_gain"]
        # drive first layer: z_ov -> z_ov - g d_cmd / d_ov z_cmd - g m_cmd / d_ov, per frame
        w0, b0 = f64["mlp.0.weight"].clone(), f64["mlp.0.bias"].clone()
        w0_new, b0_new = w0.clone(), b0.clone()
        for k in range(FRAMES):
            ov, cmd = k * FRAME + ODOM_VX, k * FRAME + CMD_VX
            w0_new[:, cmd] += w0[:, ov] * (-g * d[cmd] / d[ov])
            b0_new += w0[:, ov] * (-g * m[cmd] / d[ov])
        self.d0 = self._lin(w0_new, b0_new)
        self.d1 = self._lin(f64["mlp.2.weight"], f64["mlp.2.bias"])
        self.d2 = self._lin(f64["mlp.4.weight"], f64["mlp.4.bias"])
        self.y0 = self._lin(f64["yaw.residual.0.weight"], f64["yaw.residual.0.bias"])
        self.y1 = self._lin(f64["yaw.residual.2.weight"], f64["yaw.residual.2.bias"])
        # output: [c - dd, c + dd, hipL, hipR] on [h (128), yaw hidden (32), z[0:25]]
        w6, b6 = f64["mlp.6.weight"], f64["mlp.6.bias"]
        w4, b4 = f64["yaw.residual.4.weight"][0], f64["yaw.residual.4.bias"][0]
        k0, k1 = F.softplus(f64["yaw.raw_gains"]).tolist()
        ff = float(f64["yaw.turn_ff"])
        r = s["yaw_residual_scale"]
        w_lin = torch.zeros(FRAME, dtype=torch.float64)             # linear yaw part on z of the newest frame
        w_lin[SIN_HEADING] = -k0 * d[SIN_HEADING]
        w_lin[GYRO_Z] = -k1 * d[GYRO_Z]
        w_lin[CMD_WZ] = (k1 + ff) * d[CMD_WZ]
        b_lin = -k0 * m[SIN_HEADING] - k1 * m[GYRO_Z] + (k1 + ff) * m[CMD_WZ]
        nh, ny = w6.shape[1], w4.shape[0]
        wc, bc = 0.5 * (w6[0] + w6[1]), 0.5 * (b6[0] + b6[1])
        wo = torch.zeros(N_ACT, nh + ny + FRAME, dtype=torch.float64)
        bo = torch.zeros(N_ACT, dtype=torch.float64)
        for row, sign in ((0, -1.0), (1, 1.0)):
            wo[row, :nh] = wc
            wo[row, nh:nh + ny] = sign * r * w4
            wo[row, nh + ny:] = sign * w_lin
            bo[row] = bc + sign * (r * b4 + b_lin)
        wo[2:, :nh] = w6[2:]
        bo[2:] = b6[2:]
        self.out = self._lin(wo, bo)

    @staticmethod
    def _lin(w, b):
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data = w.float().clone()
        lin.bias.data = b.float().clone()
        return lin

    def forward(self, z):
        h = F.elu(self.d2(F.elu(self.d1(F.elu(self.d0(z))))))
        n = z[:, :FRAME]
        y = F.elu(self.y1(F.elu(self.y0(n))))
        return self.out(torch.cat((h, y, n), 1))


# ---- data ----------------------------------------------------------------------------------------

def upright_rows(mean, den):
    """raw histories of a still, upright robot at the pose, with a few commands (4 equal frames; the height
    context, if any, at neutral, lowest and highest)"""
    rows = []
    for vx, wz in ((0, 0), (0.5, 0), (-0.5, 0), (0, 0.8), (1, -1), (-1, 1)):
        for height in ((0.0, -1.0, 2 / 3) if CONTEXT and not COMPACT and not KNEE109 else (None,)):
            f = np.zeros(FRAME)
            f[FEATURES.index("cos_heading_error")] = 1.0
            f[CMD_VX], f[CMD_WZ] = vx, wz
            if KNEE109:                 # knee pairs 0, height input 0
                rows.append(np.concatenate((np.tile(f, FRAMES), np.zeros(CONTEXT))))
            elif COMPACT:               # still: knee pairs, joint velocities and actions 0; input 93 is always 0
                row = np.concatenate((np.tile(f, FRAMES), np.zeros(CONTEXT)))
                row[COMPACT_ZERO] = 0.0
                rows.append(row)
            else:
                rows.append(np.concatenate((np.tile(f, FRAMES), [height] * CONTEXT)))
    return np.array(rows)


def test_set(mean, den, rng):
    """raw histories: normalized N(0, 1); N(0, 3) clipped to +-24; upright still rows"""
    z1 = rng.standard_normal((1500, N_OBS))
    z2 = np.clip(3.0 * rng.standard_normal((300, N_OBS)), -24, 24)
    raw = np.concatenate((mean + den * z1, mean + den * z2, upright_rows(mean, den)))
    if COMPACT:
        raw[:, COMPACT_ZERO] = 0.0              # StandObservation overwrites input 93 with 0
    if KNEE109:
        raw[:, N_OBS - 1] = 0.0                 # the height input is always 0
    return raw, {"N(0,1)": slice(0, 1500), "N(0,3)": slice(1500, 1800), "upright": slice(1800, len(raw))}


def calibration_set(mean, den, rng):
    """normalized rows for the int16 ranges: N(0, 1), N(0, 3), upright, and each input at +-INPUT_RANGE"""
    z = [rng.standard_normal((600, N_OBS)), np.clip(3.0 * rng.standard_normal((200, N_OBS)), -20, 20),
         (upright_rows(mean, den) - mean) / den]
    for i in range(N_OBS):
        for sign in (1.0, -1.0):
            row = 0.5 * rng.standard_normal(N_OBS)
            row[i] = sign * INPUT_RANGE
            z.append(row[None])
    return np.concatenate(z).astype(np.float32)


def errors(a, b):
    e = np.abs(a - b).max(1)
    return {"max": float(e.max()), "mean": float(e.mean()), "p99": float(np.percentile(e, 99))}


# ---- policy.json ---------------------------------------------------------------------------------

def policy_json(s, name, checkpoint, change_dir):
    a_w, a_h = s["wheel_filter_alpha"], s["hip_filter_alpha"]
    knees = N_ACT == 6
    joints = ("wheels + hips + knees" if knees else "wheels + hips") + (", live body height" if CONTEXT else "")
    obs = {
        "terms": [
            "base_ang_vel",
            "projected_gravity_xy",
            {"name": "joint_pos", "ref": {"hip_rad": s["pose_hip"], "knee_rad": s["pose_knee"]}},
            "joint_vel",
            "odom_x_since_stop",
            "odom_v",
            "yaw_error_sin_cos",
            # the frame holds the wheel and hip filter states only, also with six actions
            "last_wheel_hip_filtered" if knees else "last_action_filtered",
            "velocity_command",
        ],
    }
    if COMPACT or KNEE109:
        obs["terms"].append("last_knee_filtered")
        obs.update({"history": COMPACT_FRAMES, "layout": "compact132"} if COMPACT else
                   {"history": FRAMES, "layout": "knee109"})
    elif CONTEXT:
        obs["context"] = [dict(name="height_input", **s["height"])]
    if not COMPACT and not KNEE109:
        obs["history"] = FRAMES
    obs.update({"frame_major": True, "newest_first": True,
                "normalizer": "host_normalization.json", "pre_scale": None})
    actions = [{"joint": "left_wheel", "scale": s["wheel_scale"]},
               {"joint": "right_wheel", "scale": s["wheel_scale"]},
               {"joint": "left_hip", "scale": s["hip_scale"]},
               {"joint": "right_hip", "scale": s["hip_scale"]}]
    alpha = [a_w, a_w, a_h, a_h]
    if KNEE109:                         # FullCadAction: one scale, the clip range = the CAD limits
        actions[2:] = [{"joint": j, "scale": s["hip_scale"], "clip": s["hip_clip"]} for j in ("left_hip", "right_hip")]
        actions += [{"joint": j, "scale": s["knee_scale"], "clip": s["knee_clip"]} for j in ("left_knee", "right_knee")]
        alpha += [s["knee_filter_alpha"]] * 2
    elif COMPACT:                       # CadActions: two slopes per leg joint
        actions[2:] = [{"joint": j, "scale": s["hip_scale_pos"], "scale_neg": s["hip_scale_neg"]}
                       for j in ("left_hip", "right_hip")]
        actions += [{"joint": j, "scale": s["knee_scale_pos"], "scale_neg": s["knee_scale_neg"]}
                    for j in ("left_knee", "right_knee")]
        alpha += [s["knee_filter_alpha"]] * 2
    elif knees:
        actions += [{"joint": "left_knee", "scale": s["knee_scale"]}, {"joint": "right_knee", "scale": s["knee_scale"]}]
        alpha += [s["knee_filter_alpha"]] * 2
    commands = {"vx_range": [-s["max_vx"] or 0.0, s["max_vx"]], "wz_range": [-s["max_wz"] or 0.0, s["max_wz"]]}
    if KNEE109:
        commands.update({k: s[k] for k in ("vx_slew", "wz_slew") if s[k] > 0})
        what = ("stand only (vx = wz = 0)" if s["max_vx"] == 0 and s["max_wz"] == 0 else
                "forward/back/turn on live vx, wz (ramped %g m/s^2, %g rad/s^2)" % (s["vx_slew"], s["wz_slew"]))
        about = ("RBR1 Isaac %s (%s, StandingSixActor 109 -> 6, full CAD actions): wheels + hips + knees, %s. "
                 "2026-12-06 3D model (joint_zero). Handoff README.md (knee109)"
                 % (os.path.basename(checkpoint), os.path.basename(os.path.realpath(change_dir)), what))
    elif COMPACT:
        commands.update({k: s[k] for k in ("vx_slew", "wz_slew") if s[k] > 0})
        what = ("stand only (vx = wz = 0)" if s["max_vx"] == 0 and s["max_wz"] == 0 else
                "forward/back on live vx (wz 0), ramped %g m/s^2" % s["vx_slew"] if s["max_wz"] == 0 else
                "forward/back/turn on live vx, wz")
        about = ("RBR1 Isaac %s (%s, CompactActor 132 -> 6, CAD two-slope actions): wheels + hips + knees, %s. "
                 "2026-12-06 3D model (joint_zero). DEPLOYMENT_1499_3499.md"
                 % (os.path.basename(checkpoint), os.path.basename(os.path.realpath(change_dir)), what))
    else:
        about = ("RBR1 Isaac %s (proj_1 Proj1-Balance-RBR1, %s): %s, balance, get-up, forward/back/turn "
                 "on live vx, wz%s. 2026-12-06 3D model (joint_zero). README.md"
                 % (os.path.basename(checkpoint), os.path.basename(os.path.realpath(change_dir)), joints,
                    "" if knees else "; knees hold"))
    return {
        "about": about,
        "rate_hz": 100,
        "policy": {"type": "rknn", "path": name + ".rknn"},
        "obs": obs,
        "commands": commands,
        "joint_zero": JOINT_ZERO_DEG,
        "default_pose": {"hip_rad": s["leg_servo_targets"][0], "knee_rad": s["leg_servo_targets"][2]},
        "actions": actions,
        "action_clip": 1.0,
        "action_filter_alpha": alpha,
        "gains": {"hip": [20000, 120], "knee": [40000, 100], "wheel": [3, 42]},
    }


def policy_text(pj):
    """policy.json in the style of the hand-written ones: one line per key, terms and actions one per line"""
    one = lambda v: json.dumps(v)
    obs = pj["obs"]
    lines = ["{"]
    for k, v in pj.items():
        if k == "obs":
            lines.append('  "obs": {')
            lines.append('    "terms": [')
            lines.append(",\n".join("      " + one(t) for t in obs["terms"]))
            lines.append("    ],")
            if "context" in obs:
                lines.append('    "context": [')
                lines.append(",\n".join("      " + one(t) for t in obs["context"]))
                lines.append("    ],")
            rest = [k2 for k2 in obs if k2 not in ("terms", "context")]
            lines.append(",\n".join('    "%s": %s' % (k2, one(obs[k2])) for k2 in rest))
            lines.append("  },")
        elif k == "actions":
            lines.append('  "actions": [')
            lines.append(",\n".join("    " + one(a) for a in v))
            lines.append("  ],")
        else:
            lines.append('  "%s": %s,' % (k, one(v)))
    lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    text = "\n".join(lines) + "\n"
    if json.loads(text) != pj:
        raise RuntimeError("policy_text changed the content")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", help="model_<N>.pt in CHANGE_FOLDER/model/")
    ap.add_argument("out", help="the model folder to write")
    ap.add_argument("name", help="base name of the .rknn / .onnx")
    ap.add_argument("--change-dir", help="the training's change folder (default: the checkpoint's ../, or its own "
                                         "folder when env.yaml and agent.yaml are next to it)")
    args = ap.parse_args()
    ckpt = os.path.realpath(args.checkpoint)
    change_dir = args.change_dir or os.path.dirname(os.path.dirname(ckpt))
    if not args.change_dir and not os.path.exists(os.path.join(change_dir, "params", "env.yaml")) and \
            os.path.exists(os.path.join(os.path.dirname(ckpt), "env.yaml")):
        change_dir = os.path.dirname(ckpt)          # a handoff folder: env.yaml, agent.yaml next to the .pt
    s = training_settings(change_dir)
    configure(s["context"], s["n_actions"], s["compact"], s["knee109"])
    os.makedirs(args.out, exist_ok=True)

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    if tuple(sd["mlp.0.weight"].shape) != (s["hidden_dims"][0], N_OBS) or tuple(sd["mlp.6.weight"].shape) != (N_ACT, 128):
        sys.exit("unexpected actor shapes: %s -> %s, expected %d -> %d" % (
            tuple(sd["mlp.0.weight"].shape), tuple(sd["mlp.6.weight"].shape), N_OBS, N_ACT))
    layout = ck.get("obs_layout")
    if layout not in (None, OBS_LAYOUT_OLDEST_FIRST) or (layout is None) != s["newest_first"]:
        sys.exit("checkpoint history layout %s does not match the training's observations (%s)"
                 % (layout, "newest first" if s["newest_first"] else "oldest first"))
    if layout == OBS_LAYOUT_OLDEST_FIRST:
        sd = newest_first(sd)
        print("history frames reordered from oldest first (checkpoint) to newest first (robot)")
    torch.set_grad_enabled(False)
    orig, fold = Original(sd, s).eval(), Folded(sd, s).eval()
    mean = sd["obs_normalizer._mean"][0].double().numpy()
    den = (sd["obs_normalizer._std"][0].double() + EPS).numpy()

    rng = np.random.default_rng(20261207)
    raw, parts = test_set(mean, den, rng)
    z = (raw - mean) / den
    a_orig = orig(torch.tensor(raw, dtype=torch.float32)).double().numpy()
    a_fold = fold(torch.tensor(z, dtype=torch.float32)).double().numpy()
    fold_err = errors(a_orig, a_fold)
    print("folded vs original (float32): max %.2e, mean %.2e" % (fold_err["max"], fold_err["mean"]))
    if fold_err["max"] > 1e-4:
        sys.exit("the folded model does not match the original")

    onnx_path = os.path.join(args.out, args.name + ".onnx")
    torch.onnx.export(fold, torch.zeros(1, N_OBS), onnx_path, input_names=["obs"], output_names=["action"],
                      opset_version=13, dynamic_axes=None)
    with open(os.path.join(args.out, "host_normalization.json"), "w") as f:
        json.dump({"about": "RSL-RL EmpiricalNormalization of %s: (obs - mean) / (std + 0.01); 4 frames x 25, "
                            "newest first%s" % (os.path.basename(ckpt),
                                                ", then 4 knee pairs and 2 older 12-value records (compact132)"
                                                if COMPACT else ", then 4 knee pairs and the height input 0 (knee109)"
                                                if KNEE109 else ", then the height input" if CONTEXT else ""),
                   "mean": mean.tolist(), "denominator": den.tolist()}, f, indent=1)

    # int16 RKNN
    from rknn.api import RKNN
    calib = calibration_set(mean, den, np.random.default_rng(7))
    cdir = os.path.join(args.out, ".calib")
    os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "dataset.txt"), "w") as f:
        for i, row in enumerate(calib):
            np.save(os.path.join(cdir, "c%04d.npy" % i), row[None])
            f.write("c%04d.npy\n" % i)              # relative to dataset.txt (rknn-toolkit2 resolves it so)
    rk = RKNN(verbose=False)
    rk.config(target_platform="rv1106", quantized_dtype=QUANT, quantized_algorithm="normal",
              quantized_method="layer", optimization_level=3)
    if rk.load_onnx(model=onnx_path) != 0:
        sys.exit("load_onnx failed")
    if rk.build(do_quantization=True, dataset=os.path.join(cdir, "dataset.txt")) != 0:
        sys.exit("build failed")
    rknn_path = os.path.join(args.out, args.name + ".rknn")
    if rk.export_rknn(rknn_path) != 0:
        sys.exit("export_rknn failed")
    if rk.init_runtime() != 0:
        sys.exit("simulator init failed")
    a_sim = np.array([rk.inference(inputs=[row[None].astype(np.float32)])[0][0] for row in z], dtype=np.float64)
    rk.release()
    for p in os.listdir(cdir):
        os.remove(os.path.join(cdir, p))
    os.rmdir(cdir)

    clip = lambda a: np.clip(a, -1.0, 1.0)
    sim_err = {k: errors(clip(a_orig[sl]), clip(a_sim[sl])) for k, sl in parts.items()}
    for k, e in sim_err.items():
        print("int16 simulator vs float32 (clipped), %-8s max %.2e, p99 %.2e, mean %.2e"
              % (k, e["max"], e["p99"], e["mean"]))

    np.savez(os.path.join(args.out, "io_examples.npz"), raw=raw.astype(np.float32), normalized=z.astype(np.float32),
             fp32_action=a_orig.astype(np.float32))
    pj = policy_json(s, args.name, ckpt, change_dir)
    with open(os.path.join(args.out, "policy.json"), "w") as f:
        f.write(policy_text(pj))
    report = {
        "checkpoint": ckpt, "iteration": ck.get("iter"), "change_dir": os.path.realpath(change_dir),
        "rknn_toolkit2": "2.3.2", "target": "rv1106", "quantized_dtype": QUANT, "quantized_algorithm": "normal",
        "input_range": "calibrated to |normalized| <= %g (dfp: the int16 range is the next power of 2)" % INPUT_RANGE,
        "input": "obs int16 [1, %d]: (raw - mean) / denominator, host_normalization.json" % N_OBS,
        "output": "action int16 [1, %d]: mean actions [wheelL, wheelR, hipL, hipR%s], before the clip to +-1"
                  % (N_ACT, ", kneeL, kneeR" if N_ACT == 6 else ""),
        "calibration": "%d rows: N(0,1) 600, N(0,3) clipped +-20 200, upright %d, each input at +-%g (%d)"
                       % (len(calib), len(upright_rows(mean, den)), INPUT_RANGE, 2 * N_OBS),
        "folded_vs_original": fold_err,
        "int16_simulator_vs_fp32_clipped": sim_err,
        "training_settings": s,
        "features": list(FEATURES) + (["compact132 extra %d" % i for i in range(CONTEXT)] if COMPACT else
                                      ["kneeL_filtered_f%d" % (i // 2) if i % 2 == 0 else "kneeR_filtered_f%d" % (i // 2)
                                       for i in range(8)] + ["height_input_0"] if KNEE109 else
                                      ["height_input"] if CONTEXT else []),
    }
    with open(os.path.join(args.out, "export_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
