#!/usr/bin/env python3
"""Package a trackingRL follow checkpoint (rsl-rl MLPModel) for run_policy_mlp_follow (host: torch, PyYAML).

    rv1106c_env/bin/python tools/export_follow_cpu.py ~/Downloads/trackingRL_2500_wheel_inputs_handoff/model_2500.pt \
        models/trackingRL_2500_follow

agent.yaml and env.yaml must be next to the checkpoint (the handoff zip). Writes OUT/follow.f32:
    "FOLWF32\\0", uint32 inputs, outputs, history, frame, layer count L, then L + 1 uint32 sizes,
    then per layer weights [outputs][inputs] and biases [outputs], float32 little-endian; ELU between layers.
"""
import argparse
import hashlib
import struct
import sys
from pathlib import Path

import torch
import yaml

# run_policy_mlp_follow.c builds exactly these 18 values per frame, oldest frame first
FEATURES = ['ex', 'ey', 'bbox_width', 'bbox_height', 'visible', 'bbox_age', 'cut_left', 'cut_right', 'cut_top',
            'cut_bottom', 'v_left', 'v_right', 'pitch', 'pitch_rate', 'last_vx_cmd', 'last_wz_cmd', 'lost_time',
            'yaw_since_seen']
# and assumes this environment (the constants in run_policy_mlp_follow.c)
ENV = {'dt': 0.05, 'target_distance': 2.0, 'target_depth_half_range': 0.25, 'target_image_half_width': 0.08,
       'vx_forward': 1.0, 'vx_reverse': 1.0, 'wz_max': 1.0, 'vx_slew': 0.5, 'wz_slew': 2.0, 'search_s': 3.0,
       'wheel_speed_observations': True}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('out', type=Path, help='output folder, e.g. models/trackingRL_2500_follow')
    args = p.parse_args()

    agent = yaml.safe_load((args.checkpoint.parent / 'agent.yaml').read_text())
    env = yaml.safe_load((args.checkpoint.parent / 'env.yaml').read_text())['env']
    spec = agent['deployment']
    data = args.checkpoint.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec['checkpoint_sha256']:
        sys.exit('checkpoint sha256 differs from agent.yaml deployment.checkpoint_sha256')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if list(checkpoint['features']) != FEATURES or spec['observation_features'] != FEATURES:
        sys.exit('observation features differ from the 18 run_policy_mlp_follow builds: %s' % spec['observation_features'])
    if checkpoint['env_config'] != env:
        sys.exit('env.yaml differs from the checkpoint env_config')
    for key, value in ENV.items():
        if env.get(key) != value:
            sys.exit('env.%s is %r; run_policy_mlp_follow.c assumes %r' % (key, env.get(key), value))
    if agent['actor']['class_name'] != 'MLPModel' or agent['actor']['activation'] != 'elu':
        sys.exit('expected an ELU MLPModel actor')
    if spec['action_order'] != ['vx', 'wz'] or spec['action_clip'] != [-1, 1] or not spec['deterministic_output']:
        sys.exit('expected deterministic [vx, wz] actions clipped to [-1, 1]')

    history, frame = spec['history'], len(FEATURES)
    sizes = [spec['input_dim'], *agent['actor']['hidden_dims'], len(spec['action_order'])]
    if sizes[0] != history * frame:
        sys.exit('input_dim %d != history %d x %d features' % (sizes[0], history, frame))
    state = checkpoint['actor_state_dict']
    names = sorted({k.rsplit('.', 1)[0] for k in state if k.startswith('mlp.')}, key=lambda n: int(n.split('.')[1]))
    if len(names) != len(sizes) - 1:
        sys.exit('expected %d linear layers, found %s' % (len(sizes) - 1, names))
    if any(k.startswith(('obs_normalizer', 'normalizer')) for k in state):
        sys.exit('the actor has an observation normalizer; this exporter does not fold it')

    out = bytearray(b'FOLWF32\0')
    out += struct.pack('<5I', sizes[0], sizes[-1], history, frame, len(names))
    out += struct.pack('<%dI' % len(sizes), *sizes)
    for i, name in enumerate(names):
        w, b = state[name + '.weight'].float(), state[name + '.bias'].float()
        if tuple(w.shape) != (sizes[i + 1], sizes[i]) or tuple(b.shape) != (sizes[i + 1],):
            sys.exit('%s is %s, expected %dx%d' % (name, tuple(w.shape), sizes[i + 1], sizes[i]))
        if not (torch.isfinite(w).all() and torch.isfinite(b).all()):
            sys.exit('%s has non-finite values' % name)
        out += w.contiguous().numpy().astype('<f4').tobytes() + b.numpy().astype('<f4').tobytes()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'follow.f32').write_bytes(out)
    print('%s: update %d, %s, %d bytes' % (args.out / 'follow.f32', checkpoint['update'],
                                         ' -> '.join(map(str, sizes)), len(out)))


if __name__ == '__main__':
    main()
