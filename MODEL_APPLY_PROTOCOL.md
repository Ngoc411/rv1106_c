# Model apply protocol: from a model path to the command that runs it

- **Given:** a model path on the PC.
- **The result:**
  - the model's folder in the standard form (`MODEL_FOLDER.md`);
  - that folder on the robot's RV1106, checked on its NPU;
  - the commands that run it (section 7).

Do the steps in order. Each step says where it runs: **PC** or **board**. If a check fails, stop and report it; do not hand out a run command.

This covers the MLP runner, `run_policy_mlp.py`: MLP `.rknn` policies and the LQR controllers. GRU models use `run_policy_gru.py` and a `run_config.json`; see `AGENTS.md`, section 1 A.

## 0. Where things are

| | |
|---|---|
| **PC** | This project, `~/rv1106`: a mirror of the board's project folder. Training: `~/Isaac_projects/proj_1`. RKNN toolkit: `rv1106c_env/bin/python` (rknn-toolkit2 2.3.2; to install, see the docstring of `tools/export_proj1_rknn.py`). |
| **Board** | The robot's RV1106 (Luckfox): `ssh root@10.10.61.32`. The root password is not kept in this file. BusyBox, Python 3.11, standard library only. |
| **Project folder on the board** | `/opt/lumi/highlv/src/rv1106` (the same folder as `/userdata/highlv/src/rv1106`). |
| **Model folder** | `~/rv1106/models/<FOLDER>/` on the PC, copied to `/opt/lumi/highlv/src/rv1106/models/<FOLDER>/` on the board. |

`<FOLDER>`: what the model is, then the export date, for example `rbr1_6699_robust_motion_rknn_20261208`. Letters, digits and `_` only (`MODEL_FOLDER.md`, section 1).

## 1. What is the path?

| The path is | It is | Go to |
|---|---|---|
| `~/Isaac_projects/proj_1/change_logs/<DATE>/<CHANGE>/model/model_<N>.pt` | a checkpoint of the Isaac task `Proj1-Balance-RBR1` | 2A |
| a folder with a `.rknn` and the trainer's notes (`DEPLOYMENT.md`, `README.md`, `host_normalization.json`, …) but no `policy.json` | a trainer's handoff | 2B |
| a folder with a `.rknn` and a `policy.json` | a folder made for this runner | 2C |
| a folder with an old MLP `run_config.json` and no `policy.json` | an old-runner folder | `python3 tools/convert_run_config.py models/<FOLDER>`, then 2C |
| a GRU model (its `.rknn` has a second input, the hidden state) | the GRU runner | `AGENTS.md`, section 1 A |
| any other `.pt`, `.onnx` or `.rknn` | no export tool here | stop and ask |

Read the training notes first. Stop and ask if they say this model was rejected, or name another model to test.

## 2A. A checkpoint of `Proj1-Balance-RBR1` (PC)

1. **Read the change folder:** `RESULT.md`, `EVAL.md`, `CHANGES.md`, and `REAL_ROBOT_REPORT.md` if there is one. Note:
   - what is new;
   - how it was evaluated;
   - the cautions for the robot.

2. **Is the interface the same?** Compare the code and the parameters with the change folder of the last RBR1 model on the board (`AGENTS.md` lists it):

   ```sh
   C=~/Isaac_projects/proj_1/change_logs
   diff -r -x __pycache__ $C/<OLD_DATE>/<OLD_CHANGE>/code/src $C/<DATE>/<CHANGE>/code/src
   diff $C/<OLD_DATE>/<OLD_CHANGE>/params/env.yaml $C/<DATE>/<CHANGE>/params/env.yaml
   ```

   - **Go on** if only training conditions changed: randomization, rewards, pushes, curriculum, delays added in simulation.
   - **Stop** if anything changed in:
     - what the observation computes: `mdp/observations.py` and the functions it calls, `core.py`;
     - the actions: `mdp/actions.py` (scales, the filter, servo targets, which joints);
     - the actor: `agents/wheel_motion_actor.py`;
     - the pose, the IMU filters, the gains or the rate.

     The runner's obs terms may then no longer match. The obs need a new check against the training's observer, and maybe a new term. The export tool stops on actor settings it does not know, but it does not catch every change of meaning.

3. **Names:**
   - `<FOLDER>` = `rbr1_<N>_<TAG>_motion_rknn_<YYYYMMDD>`, where `<TAG>` is the training run's word (`contacts`, `robust`, …) and `<YYYYMMDD>` the export date;
   - `<NAME>` = `rbr1_<N>_<TAG>_dfp16`.

4. **Export,** from `~/rv1106`:

   ```sh
   rv1106c_env/bin/python tools/export_proj1_rknn.py $C/<DATE>/<CHANGE>/model/model_<N>.pt models/<FOLDER> <NAME>
   ```

   - **Settings:** the tool reads the training settings from the change folder's `params/`. For a checkpoint still in `logs/rsl_rl/…`, add `--change-dir $C/<DATE>/<CHANGE>`.
   - **What it writes:** `policy.json`, `<NAME>.rknn`, `<NAME>.onnx`, `host_normalization.json`, `io_examples.npz` and `export_report.json`.
   - **Check its last lines:**
     - folded vs original at most about 1e-5;
     - int16 simulator vs float32 at most about 2e-3.

     For comparison, model_5200 gave 6.6e-7 and 7.2e-4, and model_6699 gave 1.2e-6 and 9.9e-4.
   - **Quantization:** keep `QUANT = "w16a16i_dfp"` in the tool. Affine int16 (`w16a16i`) passes the PC simulator, but on the board's NPU it gives wrong, saturated actions.

5. **Write `README.md`.** Copy the last RBR1 folder's README, then update:
   - the checkpoint, and what is new;
   - the export figures;
   - the cautions from the training notes.

   The board figures are added in step 6.

Then step 3.

## 2B. A trainer's handoff folder (PC)

1. Copy it to `~/rv1106/models/<FOLDER>/`. Keep all its files: the runner ignores the ones it does not use.
2. **Write `policy.json`** from the trainer's notes, following `MODEL_FOLDER.md`, sections 3 and 4. Every value comes from the notes; guess nothing. If a value is missing, ask.
   - **Obs terms:** in the trained order and sizes, with `history`, `frame_major`, `newest_first` and `normalizer`.
   - **`joint_zero`:** add it if the model was trained on the new 3D model, from 2026-12-07 (`MODEL_FOLDER.md`, section 3.1).
   - **`default_pose`:** the trained servo target of the legs, which is not the obs reference.
   - **The rest:** `actions` with their scales, `action_clip`, the action filter, `gains`, `rate_hz`, and `commands` (the trained vx and wz ranges).
3. **Compare each obs value** with the term's definition (`python3 obs_terms.py`).
   - **No term computes the value:** stop. It needs a new term in `obs_terms.py`, which is a runner change; see step 4.3.
   - **A small difference:** for example, the yaw reference integrates the current wz instead of the previous one, or the trainer ramps the commands. Write it in the README and in your report.

Then step 3.

## 2C. A folder made for this runner (PC)

Check its `policy.json` against its notes, as in 2B steps 2 and 3. Then step 3.

## 3. Check the folder (PC)

```sh
cd ~/rv1106
python3 run_policy_mlp.py --models | grep <FOLDER>          # OK, or FAIL with the reason
```

This checks `policy.json`, the files it names and the normalizer size. The `.rknn` input and output sizes are checked on the board, in step 5.

## 4. Upload (PC → board)

1. **Look before writing.** Is there already a folder of that name on the board?

   ```sh
   ssh root@10.10.61.32 'ls /opt/lumi/highlv/src/rv1106/models/'
   ```

   If `<FOLDER>` is there with other contents, do not overwrite it; ask.

2. **Copy:**

   ```sh
   cd ~/rv1106/models
   tar cf - <FOLDER> | ssh root@10.10.61.32 'tar xf - -C /opt/lumi/highlv/src/rv1106/models'
   ```

   `scp -O -r <FOLDER> root@10.10.61.32:/opt/lumi/highlv/src/rv1106/models/` also works.

3. **Compare:**

   ```sh
   diff <(cd <FOLDER> && sha256sum * | sort -k2) \
        <(ssh root@10.10.61.32 'cd /opt/lumi/highlv/src/rv1106/models/<FOLDER> && sha256sum *' | sort -k2) && echo identical
   ```

   This must print `identical`.

**If the runner code changed** for this model (a new term or a new key in `obs_terms.py`, `model_config.py` or `run_policy_mlp.py`):
- the new code must leave the old models unchanged: `python3 tests/parity_mlp.py` on the PC, then `python3 tests/parity_mlp.py --npu` on the board;
- keep a copy of each board file you replace, `<file>.before_<TAG>`;
- check the uploaded files with `sha256sum`, as above.

## 5. Check on the board

```sh
ssh root@10.10.61.32
cd /opt/lumi/highlv/src/rv1106
python3 run_policy_mlp.py --models                                  # <FOLDER> must say OK
python3 tools/check_io_examples.py models/<FOLDER>                  # the NPU against float32
python3 run_policy_mlp.py --model models/<FOLDER> --model-test      # the model alone, the robot does not move
```

None of these moves the robot.

| Check | Pass |
|---|---|
| `--models` | `<FOLDER>` OK. |
| `tools/check_io_examples.py` | Ends in `PASS`: every action within 5e-3 of float32 (RBR1: about 1e-3), and 0 rows at the int16 input limit. |
| `--model-test` | Runs to the end. It prints the tensors (both int16), the actions of a still, upright robot, the inference time (an MLP with 100 inputs takes about 0.5 ms), and a `leg pose:` line, needed in step 7. |

- **`check_io_examples.py` says `FAIL`:**
  - errors near 1, or actions stuck at ±1: the `.rknn` is affine int16; export it again as `w16a16i_dfp`;
  - other errors: stop and report.
- **It says `nothing to check`:** the folder has no `io_examples.npz` with `raw` / `normalized` / `fp32_action`. Compare the `--model-test` actions with the trainer's notes instead, and write in the README that the NPU was not checked against float32.
- **The `--model-test` actions:** with the legs at the servo target, a still model can still give a steady action (model_5200: −0.3 on the wheels). That is not a failure: write it in the README.

## 6. Documents (PC, then board)

1. In the folder's `README.md`, add the board figures: the `check_io_examples.py` line and the inference time.
2. In `AGENTS.md`:
   - add a row to "Model folders on the board";
   - add an entry to the model details;
   - if the model replaces another, update that model's entry.
3. **Upload.** The board's `AGENTS.md` must differ from the PC's only by your edits:

   ```sh
   cd ~/rv1106
   diff <(ssh root@10.10.61.32 'cat /opt/lumi/highlv/src/rv1106/AGENTS.md') AGENTS.md
   tar cf - AGENTS.md models/<FOLDER>/README.md | ssh root@10.10.61.32 'tar xf - -C /opt/lumi/highlv/src/rv1106'
   ```

## 7. Return the command

This block, filled in, is the result. `A B C D` are the four numbers after `move_speed` on the `leg pose:` line of `--model-test`.

```sh
# <FOLDER>: <what it is, one line>. Checked on the board <DATE>: NPU vs float32 max <ERROR>, <MS> ms.
# On the robot (ssh root@10.10.61.32). Support the robot first; /dev/ttyS2 must be free.
cd /opt/lumi/highlv/src/rv1106
python3 ESP_link.py -q torque on
python3 ESP_link.py -q move_speed A B C D 0 0 --speed 50
python3 run_policy_mlp.py --model models/<FOLDER>
# Stop: Ctrl+C, or press and release gamepad button 316. Torque stays on (AUTO_INIT = False), so then:
python3 ESP_link.py -q torque off
```

The same run as one line:

```sh
cd /opt/lumi/highlv/src/rv1106 && python3 ESP_link.py -q torque on && python3 ESP_link.py -q move_speed A B C D 0 0 --speed 50 && python3 run_policy_mlp.py --model models/<FOLDER>
```

Ctrl+C during `move_speed` ends the line before the runner starts.

Under the block, add:
- where the model has been tested: simulation, HIL, or the robot;
- the cautions from its README, for example "on the ground, supported, not lifted";
- whether the gamepad drives it: a policy with a command term reads vx and wz from the gamepad.

### Example: model_6699 (2026-12-08)

```sh
# rbr1_6699_robust_motion_rknn_20261208: RBR1 Isaac model_6699, wheels + hips, balance, get-up, forward/back/turn.
# Checked on the board 2026-12-08: NPU vs float32 max 9.8e-4, 0.52 ms.
cd /opt/lumi/highlv/src/rv1106
python3 ESP_link.py -q torque on
python3 ESP_link.py -q move_speed -7367 7367 1136 -1136 0 0 --speed 50
python3 run_policy_mlp.py --model models/rbr1_6699_robust_motion_rknn_20261208
python3 ESP_link.py -q torque off      # after Ctrl+C or button 316
```

- **Tested:** Isaac Lab only; not yet on the robot.
- **How to run it:** on the ground, supported, not lifted. Start near upright (±2°).
- **Commands:** the gamepad drives vx and wz.
