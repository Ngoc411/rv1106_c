# RV1106 robot controller

- `build/` — programs built for the RV1106 board
- `src/`, `inc/` — C source and headers
- `models/` — policy models

## How to run

Run the commands on the board, from the project folder (`/root/rv1106_c`).

The robot moves in both steps. Keep it clear of people and objects, and be ready to stop it with `Ctrl+C`.

### 1. Move the joints to the start pose

```sh
./build/esp_link quiet move_speed -7605 7605 1652 -1652 0 0 speed 100
```

Arguments of `move_speed`, in order: `left_hip right_hip left_knee right_knee left_wheel right_wheel`. `speed` is the maximum speed in deg/s.

### 2. Run the policy

```sh
build/run_policy_gru_cpu --model models/motion/rbr1_oldbody_bigwheel_gru256_drive_and_recover_steplanding_selftrim_gate15_wait0_vx3_acc0p6_19600_cpu
```

The program checks the start pose first, and stops if the joints are not there (repeat step 1).

Commands come from the gamepad. Stop with the gamepad stop button or `Ctrl+C`.

## Motor torque

```sh
build/esp_link torque on     # if the joints do not move
build/esp_link torque off    # release the motors (the robot is no longer held)
```

The gamepad stop button leaves torque on, so the legs keep their position.
