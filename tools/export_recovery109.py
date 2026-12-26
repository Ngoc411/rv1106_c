#!/usr/bin/env python3
"""
PC only (not the board). Export the recovery20 get-up bundle (pose100_2499_va_recovery20_fp32.zip, recovery20/:
actor_15 (base), actor_11 (alternate), FORECAST_SELECTOR.pt, the deployment agent.yaml / env.yaml and README.md)
to a CPU model folder for run_policy_mlp_cpu:
    rv1106c_env/bin/python tools/export_recovery109.py RECOVERY20_FOLDER models/rbr1_recovery20_cpu

The folder gets base.f32 and alternate.f32 (the folded actors, policy_cpu.c format, 109 -> 6), selector.f32 (the
README's RBSEL001 format, read by policy_cpu.c), host_normalization.json (both actors share one normalizer) and
policy.json (obs layout knee109, obs.odom_gate, per-action clip ranges, policy.alternate / policy.selector).
Both actors are checked against the original actor arithmetic; with --trainer-c, also against the trainer's own
c_fp32 files (RBCPU109 / RBSEL001).
"""
import argparse
import io
import json
import os
import struct
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_proj1_rknn as ex          # noqa: E402  the RBR1 actor (Original) and its folding (Folded)
import export_policy_cpu as cpu         # noqa: E402  ONNX -> policy.f32

JOINT_ZERO_DEG = {"hip_deg": 134.5, "knee_deg": 65.0}
GAINS = {"hip": [20000, 120], "knee": [40000, 100], "wheel": [3, 42]}


def actor(path, s):
    sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    if tuple(sd["mlp.0.weight"].shape) != (s["hidden_dims"][0], 109) or tuple(sd["mlp.6.weight"].shape) != (6, 128):
        sys.exit("%s: unexpected actor shapes" % path)
    return sd


def fold(sd, s, rng):
    """policy.f32 bytes of the folded actor, after checking it against the original arithmetic"""
    orig, folded = ex.Original(sd, s).eval(), ex.Folded(sd, s).eval()
    mean = sd["obs_normalizer._mean"][0].double().numpy()
    den = (sd["obs_normalizer._std"][0].double() + ex.EPS).numpy()
    raw = mean + den * np.concatenate((rng.standard_normal((1500, 109)),
                                       np.clip(3 * rng.standard_normal((300, 109)), -24, 24)))
    raw[:, 108] = 0.0
    with torch.no_grad():
        a = orig(torch.tensor(raw, dtype=torch.float32)).double().numpy()
        b = folded(torch.tensor((raw - mean) / den, dtype=torch.float32)).double().numpy()
    err = float(np.abs(a - b).max())
    if err > 1e-4:
        sys.exit("folded actor differs from the original: %.2e" % err)
    buf = io.BytesIO()
    torch.onnx.export(folded, torch.zeros(1, 109), buf, input_names=["obs"], output_names=["action"],
                      opset_version=13, dynamic_axes=None)
    import onnx
    data, sizes, n_obs, n_act = cpu.pack(onnx.load_from_string(buf.getvalue()))
    if (n_obs, n_act) != (109, 6):
        sys.exit("packed %d -> %d" % (n_obs, n_act))
    return data, err, raw, a


def selector_bytes(path):
    sel = torch.load(path, map_location="cpu", weights_only=False)
    net = sel["network"]
    shapes = [tuple(net["%d.weight" % i].shape) for i in (0, 2, 4)]
    if shapes != [(64, 18), (64, 64), (6, 64)]:
        sys.exit("selector layers %s" % shapes)
    vals = [np.asarray(sel["mean"], np.float32), np.asarray(sel["scale"], np.float32),
            np.array([sel["sign"], sel["progress_weight"], sel["threshold"]], np.float32)]
    for i in (0, 2, 4):
        vals += [net["%d.weight" % i].float().numpy().reshape(-1), net["%d.bias" % i].float().numpy()]
    return b"RBSEL001" + b"".join(v.astype("<f4").tobytes() for v in vals), sel


def selector_torch(sel, x):
    net = sel["network"]
    z = (torch.tensor(x, dtype=torch.float32) - torch.as_tensor(sel["mean"]).float()) / torch.as_tensor(sel["scale"]).float()
    for i in (0, 2):
        z = F.silu(z @ net["%d.weight" % i].float().T + net["%d.bias" % i].float())
    return torch.sigmoid(z @ net["4.weight"].float().T + net["4.bias"].float()).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="recovery20/ of the handoff zip")
    ap.add_argument("out", help="the CPU model folder to write")
    ap.add_argument("--trainer-c", action="store_true", help="also compare with the trainer's c_fp32/ files")
    ap.add_argument("--report", help="write the checks (and a selector probe for the C test) to this JSON file")
    args = ap.parse_args()
    agent = ex.read_yaml(os.path.join(args.folder, "agent.yaml"))
    env = ex.read_yaml(os.path.join(args.folder, "env.yaml"))
    a, o, act, pose = agent["actor"], env["observations"], env["actions"], env["pose"]
    problems = []
    if (a["input_width"], a["output_width"], a["frames"], a["context_dim"]) != (109, 6, 4, 9):
        problems.append("actor io %s" % [a["input_width"], a["output_width"], a["frames"], a["context_dim"]])
    if a["activation"] != "elu" or a["normalizer_eps"] != ex.EPS or not a["inference_uses_distribution_mean"]:
        problems.append("actor activation / eps / mean")
    if (o["width"], o["base_frame_length"], o["frames"], o["newest_first"], o["last_knee_filtered_pairs"],
            o["height_offset"], o["policy_vx"], o["policy_wz"]) != (109, 25, 4, True, 4, 0.0, 0.0, 0.0):
        problems.append("observations %s" % o)
    if list(act["folded_c_order"]) != ["LW", "RW", "LH", "RH", "LK", "RK"] or o["wheel_odom_radius_m"] != 0.0355:
        problems.append("action order / odom radius")
    sc = agent["selector"]
    if (sc["input_width"], sc["output_width"], sc["activation"], sc["output_activation"], sc["only_decide_at_first_tick"]) \
            != (18, 6, "SiLU", "sigmoid", True):
        problems.append("selector %s" % sc)
    if problems:
        sys.exit("not the recovery20 bundle this script exports:\n  " + "\n  ".join(problems))

    s = {"hidden_dims": list(a["hidden_dims"]), "yaw_hidden_dims": list(a["yaw_hidden_dims"]),
         "speed_reference_gain": float(a["speed_reference_gain"]), "yaw_residual_scale": float(a["yaw_residual_scale"])}
    ex.configure(9, 6)
    base = actor(os.path.join(args.folder, agent["experts"]["base"]), s)
    alt = actor(os.path.join(args.folder, agent["experts"]["alternate"]), s)
    for k in ("obs_normalizer._mean", "obs_normalizer._std"):
        if not torch.equal(base[k], alt[k]):
            sys.exit("base and alternate normalizers differ (%s): one host_normalization.json cannot serve both" % k)
    torch.set_grad_enabled(False)
    rng = np.random.default_rng(20261217)
    base_f32, base_err, raw, base_a = fold(base, s, rng)
    alt_f32, alt_err, _, alt_a = fold(alt, s, np.random.default_rng(20261217))
    sel_bytes, sel = selector_bytes(os.path.join(args.folder, sc["checkpoint"]))
    print("folded vs original: base %.2e, alternate %.2e" % (base_err, alt_err))

    report = {"folded_vs_original": {"base": base_err, "alternate": alt_err}}
    if args.trainer_c:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        c_dir = os.path.join(args.folder, "c_fp32")

        def rbcpu(path):
            b = open(path, "rb").read()
            v = np.frombuffer(b[8:], dtype="<f4").astype(np.float64)
            at, layers = 218, []
            for i, n in ((109, 256), (256, 256), (256, 128), (25, 64), (64, 32), (185, 6)):
                layers.append((v[at:at + i * n].reshape(n, i), v[at + i * n:at + i * n + n]))
                at += i * n + n
            return b[:8], v[:109], v[109:218], layers

        def run(c, x):
            _, m, d, L = c
            z = (x - m) / d
            elu = lambda q: np.where(q > 0, q, np.expm1(q))
            h, y = z, z[:, :25]
            for w, b in L[:3]:
                h = elu(h @ w.T + b)
            for w, b in L[3:5]:
                y = elu(y @ w.T + b)
            return np.concatenate((h, y, z[:, :25]), 1) @ L[5][0].T + L[5][1]
        for name, ref in (("base.f32", base_a), ("alternate.f32", alt_a)):
            c = rbcpu(os.path.join(c_dir, name))
            e = float(np.abs(run(c, raw) - ref).max())
            report["trainer_c_" + name] = e
            print("trainer's %s (%s) vs the original actor: %.2e" % (name, c[0].decode(), e))
        same = open(os.path.join(c_dir, "selector.f32"), "rb").read() == sel_bytes
        report["trainer_selector_identical"] = same
        print("trainer's selector.f32 byte-identical to ours: %s" % same)

    # the selector in Python on the first-tick features, for the C check: frame[3:9], base, alternate (LH.. order)
    order = [2, 3, 4, 5, 0, 1]
    feats = np.concatenate((raw[:200, 3:9], base_a[:200][:, order], alt_a[:200][:, order]), 1)
    report["selector_probe"] = {"features": feats[:5].tolist(), "outputs": selector_torch(sel, feats[:5]).tolist()}

    os.makedirs(args.out, exist_ok=True)
    for name, data in (("base.f32", base_f32), ("alternate.f32", alt_f32), ("selector.f32", sel_bytes)):
        with open(os.path.join(args.out, name), "wb") as f:
            f.write(data)
    mean = base["obs_normalizer._mean"][0].double().numpy()
    den = (base["obs_normalizer._std"][0].double() + ex.EPS).numpy()
    with open(os.path.join(args.out, "host_normalization.json"), "w") as f:
        json.dump({"about": "RSL-RL EmpiricalNormalization of %s and %s (identical): (obs - mean) / (std + 0.01); "
                            "4 frames x 25 newest first, 4 knee pairs, the height input 0 (knee109)"
                            % (agent["experts"]["base"], agent["experts"]["alternate"]),
                   "mean": mean.tolist(), "denominator": den.tolist()}, f, indent=1)
    ref, tgt = pose["observation_reference_rad"], pose["servo_target_rad"]
    lo, hi, scale = act["leg_action_lower"], act["leg_action_upper"], act["leg_scale_rad"]
    joints = ["left_hip", "right_hip", "left_knee", "right_knee"]
    pj = {
        "about": "CPU float32 RBR1 recovery20 get-up (MuJoCo-Warp 1 kHz, policy 100 Hz): base %s + alternate %s, "
                 "FORECAST_SELECTOR picks one on the first tick; odometry gated by tilt; vx = wz = 0. "
                 "2026-12-06 3D model (joint_zero). README.md of pose100_2499_va_recovery20_fp32"
                 % (agent["experts"]["base"], agent["experts"]["alternate"]),
        "rate_hz": round(1 / env["simulation"]["policy_dt_s"]),
        "policy": {"type": "cpu", "path": "base.f32", "alternate": "alternate.f32", "selector": "selector.f32",
                   "selector_min_pitch_deg": float(sc["deep_rear_min_abs_pitch_deg"])},
        "obs": {
            "terms": ["base_ang_vel", "projected_gravity_xy",
                      {"name": "joint_pos", "ref": {"hip_rad": ref[0], "knee_rad": ref[2]}},
                      "joint_vel", "odom_x_since_stop", "odom_v", "yaw_error_sin_cos", "last_wheel_hip_filtered",
                      "velocity_command", "last_knee_filtered"],
            "history": 4, "layout": "knee109", "frame_major": True, "newest_first": True,
            "odom_gate": {"enable_max_tilt_deg": o["enable_odom_max_tilt_deg"],
                          "enable_rate_rad_s": o["enable_odom_pitch_roll_rate_rad_s"],
                          "enable_ticks": o["enable_odom_ticks"], "keep_max_tilt_deg": o["odom_keep_max_tilt_deg"],
                          "keep_rate_rad_s": o["odom_keep_pitch_roll_rate_rad_s"], "slew_s": o["odom_slew_s"]},
            "normalizer": "host_normalization.json", "pre_scale": None},
        "commands": {"vx_range": [0.0, 0.0], "wz_range": [0.0, 0.0]},
        "joint_zero": JOINT_ZERO_DEG,
        "default_pose": {"hip_rad": tgt[0], "knee_rad": tgt[2]},
        "actions": [{"joint": "left_wheel", "scale": act["wheel_scale"]},
                    {"joint": "right_wheel", "scale": act["wheel_scale"]}] +
                   [{"joint": j, "scale": scale[i], "clip": [lo[i], hi[i]]} for i, j in enumerate(joints)],
        "action_clip": float(act["wheel_action_bounds"][1]),
        "action_filter_alpha": [act["wheel_filter_alpha"]] * 2 + [act["leg_filter_alpha"]] * 4,
        "gains": GAINS,
    }
    if act["wheel_action_bounds"] != [-1.0, 1.0] or pose["homing_offset_deg"] != [134.5, 134.5, 65.0, 65.0]:
        sys.exit("wheel bounds / homing offsets differ from the runner's")
    with open(os.path.join(args.out, "policy.json"), "w") as f:
        f.write(ex.policy_text(pj))
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=1)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
