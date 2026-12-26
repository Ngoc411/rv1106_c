#!/usr/bin/env python3
"""Package a folded proj_1 RBR1 ONNX policy for run_with_camera_rl-cpu (host: numpy and onnx)."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


FRAME = 25                      # the yaw branch and the output layer use the newest frame
MAX_OBS = 132                   # policy_cpu.h POLICY_CPU_MAX_OBS (obs layout compact132)


def pack(model):
    """(weights file bytes, layer sizes, inputs, actions) of a folded RBR1 graph: 4 x 25 history (+ context
    values, e.g. the height input) -> 4 actions (wheels, hips) or 6 (+ knees)"""
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError('expected one input and one output')
    dims = [[d.dim_value for d in info.type.tensor_type.shape.dim] for info in (graph.input[0], graph.output[0])]
    for info, shape in zip((graph.input[0], graph.output[0]), dims):
        if info.type.tensor_type.elem_type != onnx.TensorProto.FLOAT or len(shape) != 2 or shape[0] != 1:
            raise ValueError(f'{info.name} must be float32 [1, N]')
    n_obs, n_act = dims[0][1], dims[1][1]
    if not (4 * FRAME <= n_obs <= 4 * FRAME + 9 or n_obs == MAX_OBS) or not 2 <= n_act <= 6:
        raise ValueError(f'{n_obs} inputs -> {n_act} actions: expected {4 * FRAME}..{MAX_OBS} -> 2..6')

    weights = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    constants = {n.output[0]: numpy_helper.to_array(helper.get_attribute_value(n.attribute[0])).tolist()
                 for n in graph.node if n.op_type == 'Constant'}
    nodes = iter(n for n in graph.node if n.op_type != 'Constant')
    data = bytearray()

    def take(op, inputs=None, attributes=None):
        node = next(nodes, None)
        if not node or node.op_type != op or len(node.output) != 1 or node.domain not in ('', 'ai.onnx'):
            raise ValueError(f'expected {op} in the folded RBR1 graph')
        if inputs is not None and list(node.input) != inputs:
            raise ValueError(f'unexpected {op} inputs')
        actual = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if actual != (attributes or {}):
            raise ValueError(f'unexpected {op} attributes: {actual}')
        return node

    def dense(source, width, height=None, activation=True):
        """a Gemm (+ Elu) of `width` inputs; `height` outputs, or None: as many as its weights have"""
        node = take('Gemm', attributes={'alpha': 1.0, 'beta': 1.0, 'transB': 1})
        if len(node.input) != 3 or node.input[0] != source:
            raise ValueError('unexpected Gemm inputs')
        if height is None:
            value = weights.get(node.input[1])
            height = value.shape[0] if value is not None and value.ndim == 2 else -1
            sizes.append(height)
        for name, shape in zip(node.input[1:], ((height, width), (height,))):
            value = weights.get(name)
            if value is None or value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f'{name} must be a finite float32 tensor of shape {shape}')
            data.extend(value.astype('<f4', copy=False).tobytes())
        result = node.output[0]
        return take('Elu', [result], {'alpha': 1.0}).output[0] if activation else result

    obs = graph.input[0].name
    sizes = []
    drive = dense(obs, n_obs)
    drive = dense(drive, sizes[0])
    drive = dense(drive, sizes[1])
    node = take('Slice')
    if len(node.input) != 5 or node.input[0] != obs or [constants.get(n) for n in node.input[1:]] != [[0], [25], [1], [1]]:
        raise ValueError('the yaw branch must use the first 25 observation values')
    newest = node.output[0]
    yaw = dense(dense(newest, 25), sizes[3])
    features = take('Concat', [drive, yaw, newest], {'axis': 1}).output[0]
    if dense(features, sizes[2] + sizes[4] + 25, n_act, activation=False) != graph.output[0].name or next(nodes, None):
        raise ValueError('unexpected output graph')
    if not all(1 <= n <= 1024 for n in sizes):
        raise ValueError(f'layer sizes {sizes} outside 1..1024 (policy_cpu.c MAX_HIDDEN)')
    # "RBR1F32\0": the first exports' 100 -> 4, 256/256/128 drive, 64/32 yaw; "RBR1F32\2": 100 -> 4, the five
    # sizes follow; "RBR1F32\3": inputs, actions, then the five sizes (policy_cpu.c)
    if (n_obs, n_act) != (4 * FRAME, 4):
        return b'RBR1F32\3' + struct.pack('<7I', n_obs, n_act, *sizes) + data, sizes, n_obs, n_act
    if sizes == [256, 256, 128, 64, 32]:
        return b'RBR1F32\0' + data, sizes, n_obs, n_act
    return b'RBR1F32\2' + struct.pack('<5I', *sizes) + data, sizes, n_obs, n_act


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('onnx', type=Path)
    parser.add_argument('policy', type=Path, help='policy.json used with the same exported ONNX model')
    parser.add_argument('out', type=Path, help='new CPU model folder')
    args = parser.parse_args()
    config = json.loads(args.policy.read_text())
    obs = config['obs']
    if (config['policy']['type'] != 'rknn' or args.onnx.stem != Path(config['policy']['path']).stem or
            obs['history'] != (6 if obs.get('layout') == 'compact132' else 4) or not obs['frame_major'] or
            not obs['newest_first']):
        parser.error('expected the matching RKNN policy with four newest-first, frame-major observations '
                     '(six with obs layout compact132)')
    normalizer = (args.policy.parent / obs['normalizer']).read_bytes()
    model = onnx.load(args.onnx)
    onnx.checker.check_model(model)
    data, sizes, n_obs, n_act = pack(model)
    expected = {'compact132': MAX_OBS, 'knee109': 4 * FRAME + 9}.get(obs.get('layout'))
    if (expected or n_obs) != n_obs or (expected is None and n_obs in (MAX_OBS, 4 * FRAME + 9) and
                                        not obs.get('context')):
        parser.error(f'{n_obs} model inputs do not match obs layout {obs.get("layout")}')
    if n_act != len(config['actions']):
        parser.error(f'the model has {n_act} actions, policy.json {len(config["actions"])}')
    config['about'] = 'CPU float32 export of ' + config.get('about', args.onnx.stem)
    config['policy'] = {'type': 'cpu', 'path': 'policy.f32'}
    obs['normalizer'] = 'host_normalization.json'
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'policy.f32').write_bytes(data)
    (args.out / obs['normalizer']).write_bytes(normalizer)
    (args.out / 'policy.json').write_text(json.dumps(config, indent=2) + '\n')
    print(f'{args.out}: {n_obs} inputs -> {n_act} actions, drive {sizes[:3]}, yaw {sizes[3:]}, {len(data)} bytes')


if __name__ == '__main__':
    main()
