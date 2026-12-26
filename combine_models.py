#!/usr/bin/env python3
"""
Combine a driving model and a recovery GRU into one model folder that switches between them:

    python combine_models.py DRIVING_FOLDER RECOVERY_FOLDER OUTPUT_FOLDER

DRIVING_FOLDER   a GRU ("RBR1GRU" policy.f32) or a folded MLP ("RBR1F32" version 3), RECOVERY_FOLDER a GRU; both obs
layout knee109, 100 Hz, with the same gains, action scales, filter and joint_zero. The output uses the recovery model's
default pose; the driving model's own pose, input normalizer and action limits go into policy.f32 with it.
The fixed rule in RULE switches (no trained selector: that needs training with these two models). On the board
set_wait.py changes its numbers. Run the result with build/run_policy_gru_switch_cpu --model OUTPUT_FOLDER
"""
import json
import os
import struct
import sys

RULE = [("wheel_radius", .0355), ("trip_deg", 18), ("ahead_s", .15), ("ahead_deg", 25),     # to recovery
        ("calm_s", 0), ("back_speed", .4), ("min_recovery_s", .3), ("max_stick", .5),       # back to driving
        ("fade_go_s", .02), ("fade_back_s", .3), ("slew_vx", None), ("slew_wz", None),      # None: the driving model's
        ("release_s", 1), ("release_stick", .05), ("gate_deg", 15), ("gate_ticks", 25), ("gate_rate", .55)]
N_OBS, N_ACTIONS, FRAME = 109, 6, 25
JOINT_POS, FILTERED, KNEE_FILTERED = 5, 19, 100     # in the input: frame + 5..8, frame + 19..22, 100..107


def load(folder):
    def read(name):
        with open(os.path.join(folder, name)) as f:
            return json.load(f)
    with open(os.path.join(folder, "policy.f32"), "rb") as f:
        return read("policy.json"), read("host_normalization.json"), f.read()


def joint_ref(policy):
    for term in policy["obs"]["terms"]:
        if isinstance(term, dict) and term["name"] == "joint_pos":
            ref = term["ref"]
            return [ref["hip_rad"]] * 2 + [ref["knee_rad"]] * 2
    sys.exit("no joint_pos reference in policy.json")


def is_gru(data):
    """a 109 -> 6 GRU whose inner normalizer is mean 0, std 1 (host_normalization.json has the real one)"""
    return (data[:8] == b"RBR1GRU\1" and struct.unpack_from("<6I", data, 8)[::5] == (N_OBS, N_ACTIONS) and
            all(set(struct.unpack_from("<109f", data, 32 + 4 * N_OBS * i)) == {float(i)} for i in (0, 1)))


def floats(values):
    return struct.pack("<%df" % len(values), *values)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__.strip())
    drive_dir, recovery_dir, out_dir = sys.argv[1:]
    drive, drive_norm, drive_f32 = load(drive_dir)
    recovery, recovery_norm, recovery_f32 = load(recovery_dir)

    if not (is_gru(drive_f32) or drive_f32[:8] == b"RBR1F32\3" and
            struct.unpack_from("<2I", drive_f32, 8) == (N_OBS, N_ACTIONS)):
        sys.exit("the driving model must be a 109 -> 6 GRU (RBR1GRU) without a second normalizer, or MLP (RBR1F32 "
                 "version 3)")
    if not is_gru(recovery_f32):
        sys.exit("the recovery model must be a 109 -> 6 GRU (RBR1GRU) without a second normalizer")
    for what, get in (("rate_hz", lambda p: p["rate_hz"]), ("gains", lambda p: p["gains"]),
                      ("joint_zero", lambda p: p["joint_zero"]), ("filter", lambda p: p["action_filter_alpha"]),
                      ("obs layout", lambda p: p["obs"]["layout"]), ("action clip", lambda p: p["action_clip"]),
                      ("action scales", lambda p: [(a["joint"], a["scale"]) for a in p["actions"]])):
        if get(drive) != get(recovery):
            sys.exit("the models differ in %s: %s / %s" % (what, get(drive), get(recovery)))

    # driving action seen from the recovery pose: pose_d + scale * a = pose_r + scale * (a + offset)
    actions = drive["actions"]
    pose = [drive["default_pose"][k] - recovery["default_pose"][k] for k in ("hip_rad", "knee_rad")]
    offset = [0, 0] + [pose[i // 2] / actions[2 + i]["scale"] for i in range(4)]
    clip = [a.get("clip", [-drive["action_clip"], drive["action_clip"]]) for a in actions]
    low, high = ([c[k] + o for c, o in zip(clip, offset)] for k in (0, 1))
    for i, a in enumerate(recovery["actions"]):         # the same joint limits, or the poses were not converted right
        limit = a.get("clip", [-recovery["action_clip"], recovery["action_clip"]])
        if max(abs(limit[0] - low[i]), abs(limit[1] - high[i])) > 1e-6:
            sys.exit("%s limits do not match after the pose change" % a["joint"])

    # the driving model's inputs seen from the recovery model's: x_d = x + shift, so its mean moves by -shift
    mean = list(drive_norm["mean"])
    shift = [r - d for d, r in zip(joint_ref(drive), joint_ref(recovery))]
    for f in range(4):
        for i in range(4):
            mean[f * FRAME + JOINT_POS + i] -= shift[i]
            mean[f * FRAME + FILTERED + i] += offset[i]
        for i in range(2):
            mean[KNEE_FILTERED + 2 * f + i] += offset[4 + i]

    slew = {"slew_vx": drive["commands"]["vx_slew"], "slew_wz": drive["commands"]["wz_slew"]}
    rule = [(k, slew[k] if v is None else v) for k, v in RULE]
    data = b"RBR1MIX\1" + struct.pack("<I", len(rule)) + floats([v for _, v in rule])
    data += b"RBR1DRV\1" + floats(offset) + floats(low) + floats(high) + floats(mean)
    data += floats([1 / d for d in drive_norm["denominator"]]) + drive_f32
    data += recovery_f32[:32] + floats(recovery_norm["mean"]) + floats([1 / d for d in recovery_norm["denominator"]])
    data += recovery_f32[32 + 8 * N_OBS:]

    names = tuple(os.path.basename(os.path.normpath(d)) for d in (drive_dir, recovery_dir))
    policy = {"about": "Driving model + recovery GRU, one at a time, chosen by the rule in policy.f32 (switch_rule.json "
                       "shows it). Made by combine_models.py from %s and %s. Needs build/run_policy_gru_switch_cpu."
                       % names}
    policy.update((k, v) for k, v in recovery.items() if k != "about")
    # the odometry gate and the command ramp are done in the switch
    policy["obs"] = {k: v for k, v in recovery["obs"].items() if k != "odom_gate"}
    policy["commands"] = {k: v for k, v in drive["commands"].items() if not k.endswith("_slew")}
    os.makedirs(out_dir)
    with open(os.path.join(out_dir, "policy.f32"), "wb") as f:
        f.write(data)
    for name, content in (("policy.json", policy), ("switch_rule.json", dict(rule)),
                          ("host_normalization.json", {"mean": [0.0] * N_OBS, "denominator": [1.0] * N_OBS})):
        with open(os.path.join(out_dir, name), "w", newline="\n") as f:
            json.dump(content, f, indent=1)
            f.write("\n")
    print("wrote %s: the driving pose is hip %+.2f deg, knee %+.2f deg from the recovery pose" %
          (out_dir, pose[0] * 57.29578, pose[1] * 57.29578))


if __name__ == "__main__":
    main()
