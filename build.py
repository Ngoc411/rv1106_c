#!/usr/bin/env python3
"""
Build the C tools for the RV1106 (Luckfox Pico) on this PC with Zig, and optionally copy them to
the board. The board has no compiler: programs are built here (ARM, static) and copied over.

Needs Zig once on this PC:  python -m pip install ziglang

    python build.py                 build every program in TARGETS
    python build.py mpu9265 gamepad build only these
    python build.py run_policy_mlp  build the C policy runner
    python build.py run_policy_mlp_cpu build the standalone CPU policy runner
    python build.py run_policy_gru_cpu build the CPU runner for the GRU models
    python build.py run_policy_gru_switch_cpu build the runner for the terrain + recovery models
    python build.py run_policy_gru_npu build the runner for the GRU models on the NPU (multi-expert or one expert)
    python build.py run_policy_gru_follow_alg build the GRU balance + person following program (PID)
    python build.py run_policy_mlp_follow_alg build the same with an MLP balance model
    python build.py run_policy_mlp_follow build the MLP balance + trained follow network
    python build.py camera_stream build the camera preview and recorder
    python build.py run_with_camera build the C policy and camera launcher
    python build.py run_with_camera_rl-cpu build the camera launcher with CPU policy inference
    python build.py upload          build every program, then copy them to the board
    python build.py esp_link upload build one, then copy it
    python build.py list            show the programs and their files

Limits (speed, ramps, height) and settings: inc/config/*.h. Build again after a change there.

Output: build/<name>, a static ARM Linux program (runs on the board whatever its C library). Only those in
UCLIBC are linked to the board's own C library (folder uclibc/): they load librkaiq and librknnmrt.
On the board: chmod +x is done by upload; run with /root/rv1106_c/build/<name>.
The policy runner uses the same policy.json folders as the Python runner.
Use run_policy_mlp --help for model selection and diagnostic modes.
"""
import os
import subprocess
import sys
import tempfile

# ---------------- what to build ----------------
POLICY_RUNNER = [
    "src/run_policy_mlp.c", "src/policy_config.c", "src/policy_json.c", "src/policy_lqr.c",
    "src/policy_mlp.c", "src/policy_log.c", "src/cpu_bench.c", "src/esp_link.c", "src/uart.c", "src/gamepad.c",
    "src/mpu9265.c", "src/imu_calib.c", "src/spi.c",
]
CPU_POLICY_RUNNER = POLICY_RUNNER + ["src/policy_cpu.c", "src/policy_drive.c", "src/policy_switch.c"]
# program name -> (source files, extra libraries). List the file with main() and every library
# file it uses. To add a program, add a line here.
TARGETS = {
    "esp_link": (["src/esp_link_main.c", "src/esp_link.c", "src/uart.c"], ["-lm"]),
    "gamepad":  (["src/gamepad_main.c", "src/gamepad.c"], ["-lm", "-lpthread"]),
    "gamepad_blt": (["src/gamepad_blt.c"], []),
    "mpu9265":  (["src/mpu9265_main.c", "src/mpu9265.c", "src/imu_calib.c", "src/spi.c"], ["-lm", "-lpthread"]),
    "ping_all": (["src/ping_all.c", "src/esp_link.c", "src/uart.c"], ["-lm"]),
    "run_with_camera": (["src/run_with_camera.c", "src/policy_json.c"], ["-lm"]),
    "run_policy_mlp": (POLICY_RUNNER + ["src/policy_rknn.c", "src/elf_loader.c", "src/uclibc_compat.c"],
                       ["-lm", "-lpthread"]),
    "run_policy_mlp_cpu": (CPU_POLICY_RUNNER + ["src/run_policy_mlp_cpu.c"], ["-lm", "-lpthread"]),
    "run_policy_gru_cpu": (CPU_POLICY_RUNNER + ["src/run_policy_gru_cpu.c"], ["-lm", "-lpthread"]),
    "run_policy_gru_switch_cpu": (CPU_POLICY_RUNNER + ["src/run_policy_gru_switch_cpu.c"], ["-lm", "-lpthread"]),
    "run_policy_gru_npu": (CPU_POLICY_RUNNER + ["src/run_policy_gru_npu.c", "src/policy_npu.c"], []),
    "run_with_camera_rl-cpu": (CPU_POLICY_RUNNER + ["src/run_with_camera.c", "src/run_with_camera_rl-cpu.c"],
                            ["-lm", "-lpthread"]),
    "run_policy_gru_follow_alg": (CPU_POLICY_RUNNER + ["src/run_policy_gru_follow_alg.c", "src/follow_alg.c",
                                                       "src/camera_yolo.c"], []),
    "run_policy_mlp_follow_alg": (CPU_POLICY_RUNNER + ["src/run_policy_mlp_follow_alg.c", "src/follow_alg.c",
                                                       "src/camera_yolo.c"], []),
    "run_policy_mlp_follow": (CPU_POLICY_RUNNER + ["src/run_policy_mlp_follow.c", "src/camera_yolo.c"], []),
    "camera_stream": (["src/camera_stream.c", "src/camera_yolo.c"], []),
}
UCLIBC = ["run_policy_gru_follow_alg", "run_policy_mlp_follow_alg", "run_policy_mlp_follow", "run_policy_gru_npu",
          "camera_stream"]      # programs that dlopen the board's libraries

# ---------------- compiler ----------------
TARGET = ["-target", "arm-linux-musleabihf", "-mcpu=cortex_a7"]    # the RV1106's ARM Cortex-A7, Linux
CFLAGS = ["-O2", "-s", "-Wall", "-Wextra", "-std=gnu11", "-Iinc"]  # optimise, no debug info, warnings
OUT_DIR = "build"

# ---------------- board (for "upload") ----------------
BOARD = "root@10.10.61.32"
BOARD_PASSWORD = "luckfox"
BOARD_DIR = "/root/rv1106_c/build"
BOARD_HOSTKEY = "SHA256:9vWiSmlZsIJHYJ6nBpsYjBWbI/TayFIziuNO4J3xRGg"  # the board's ssh key ("" = ask PuTTY)
PSCP = r"D:\PuTTY\pscp.exe"         # PuTTY's copy tool
PLINK = r"D:\PuTTY\plink.exe"       # PuTTY's ssh tool
# -----------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))


def zig_cc():
    """the command that runs Zig's C compiler, or exit with how to install it"""
    cmd = [sys.executable, "-m", "ziglang"]
    try:
        r = subprocess.run(cmd + ["version"], capture_output=True, text=True)
    except OSError as e:
        sys.exit("cannot run Python's ziglang: %s" % e)
    if r.returncode != 0:
        sys.exit("Zig is not installed for this Python (%s).\nInstall it once with:\n"
                 "    python -m pip install ziglang" % sys.executable)
    return cmd + ["cc"], r.stdout.strip()


def build_uclibc(cc, flags, sources, out):
    """compile and link against the board's uClibc -> (exit code, compiler messages)"""
    import ziglang
    zig = cc[:-1]
    lib = os.path.join("uclibc", "lib")
    compile_ = zig + ["clang", "-target", "arm-linux-gnueabihf", "-mcpu=cortex-a7", "-mfpu=neon-vfpv4",
                      "-mfloat-abi=hard", "-fno-pic", "-fno-stack-protector", "-nostdinc", "-isystem",
                      os.path.join(os.path.dirname(ziglang.__file__), "lib", "include"), "-isystem",
                      os.path.join("uclibc", "include")] + [f for f in CFLAGS if f != "-s"] + flags
    messages = []
    with tempfile.TemporaryDirectory() as tmp:
        objects = [os.path.join(tmp, os.path.basename(s) + ".o") for s in sources]
        jobs = [subprocess.Popen(compile_ + ["-c", s, "-o", o], cwd=HERE, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True) for s, o in zip(sources, objects)]
        messages = [j.communicate()[0].strip() for j in jobs]
        code = max(abs(j.returncode) for j in jobs)
        if code == 0:
            def files(*names):
                return [os.path.join(lib, n) for n in names]
            r = subprocess.run(zig + ["ld.lld", "-m", "armelf_linux_eabi", "-s", "-dynamic-linker",
                                      "/lib/ld-uClibc.so.0", "--hash-style=sysv", "-z", "now", "-o", out] +
                               files("crt1.o", "crti.o", "crtbegin.o") + objects +
                               files("libuClibc-1.0.31.so", "uclibc_nonshared.a", "libpthread_nonshared.a", "libgcc.a",
                                     "crtend.o", "crtn.o"), cwd=HERE, capture_output=True, text=True)
            code = r.returncode
            messages.append((r.stdout + r.stderr).strip())
    return code, "\n".join(m for m in messages if m)


def build(name, cc):
    sources, libs = TARGETS[name]
    missing = [s for s in sources if not os.path.exists(os.path.join(HERE, s))]
    if missing:
        print("%-10s FAILED: missing %s" % (name, ", ".join(missing)))
        return False
    out = os.path.join(OUT_DIR, name)
    flags = {
        "run_policy_mlp": ["-DPOLICY_STATIC_RKNN", "-ffp-contract=off"],
        "run_policy_mlp_cpu": ["-DPOLICY_CPU_RUNNER", "-ffp-contract=off"],
        "run_policy_gru_cpu": ["-DPOLICY_CPU_RUNNER", "-ffp-contract=off"],
        "run_policy_gru_switch_cpu": ["-DPOLICY_CPU_RUNNER", "-ffp-contract=off"],
        "run_policy_gru_npu": ["-DPOLICY_CPU_RUNNER", "-DPOLICY_NPU_RUNNER", "-ffp-contract=off"],
        "run_policy_gru_follow_alg": ["-DPOLICY_CPU_RUNNER", "-ffp-contract=off"],
        "run_policy_mlp_follow_alg": ["-DPOLICY_CPU_RUNNER", "-ffp-contract=off"],
        "run_policy_mlp_follow": ["-DPOLICY_CPU_RUNNER", "-ffp-contract=off"],
        "run_with_camera_rl-cpu": ["-DPOLICY_CPU_RUNNER", "-DPOLICY_CPU_LAUNCHER", "-ffp-contract=off"],
    }.get(name, [])
    if name in UCLIBC:
        code, messages = build_uclibc(cc, flags, sources, out)
    else:
        cmd = cc + TARGET + CFLAGS + flags + sources + libs + ["-o", out]
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        code, messages = r.returncode, (r.stdout + r.stderr).strip()
    if code != 0:
        print("%-10s FAILED" % name)
        print(messages)
        return False
    size = os.path.getsize(os.path.join(HERE, out))
    print("%-10s ok   %s (%d KB)%s" % (name, out, size // 1024, "  (warnings below)" if messages else ""))
    if messages:
        print(messages)
    return True


def upload(names):
    """copy build/<name> to the board and make them executable"""
    for tool in (PSCP, PLINK):
        if not os.path.exists(tool):
            print("upload: %s not found (set PSCP / PLINK at the top of build.py)" % tool)
            return False
    files = [os.path.join(OUT_DIR, n) for n in names]
    base = ["-batch", "-pw", BOARD_PASSWORD] + (["-hostkey", BOARD_HOSTKEY] if BOARD_HOSTKEY else [])
    r = subprocess.run([PLINK] + base + [BOARD, "mkdir -p %s" % BOARD_DIR], cwd=HERE)
    if r.returncode == 0:
        r = subprocess.run([PSCP] + base + ["-q"] + files + ["%s:%s/" % (BOARD, BOARD_DIR)], cwd=HERE)
    if r.returncode == 0:
        paths = " ".join("%s/%s" % (BOARD_DIR, n) for n in names)
        r = subprocess.run([PLINK] + base + [BOARD, "chmod +x %s" % paths], cwd=HERE)
    if r.returncode != 0:
        print("upload FAILED (is the board on, and BOARD / BOARD_HOSTKEY right?)")
        return False
    print("uploaded to %s:%s: %s" % (BOARD, BOARD_DIR, " ".join(names)))
    return True


def main():
    words = sys.argv[1:]
    if "help" in words or "-h" in words:
        print(__doc__.strip())
        return 0
    if "list" in words:
        for name, (sources, libs) in TARGETS.items():
            print("%-10s %s %s" % (name, " ".join(sources), " ".join(libs)))
        return 0

    do_upload = "upload" in words
    names = [w for w in words if w != "upload"]
    unknown = [n for n in names if n not in TARGETS]
    if unknown:
        sys.exit("unknown program: %s (known: %s)" % (", ".join(unknown), ", ".join(TARGETS)))
    names = names or list(TARGETS)

    cc, version = zig_cc()
    print("zig %s, building: %s" % (version, " ".join(names)))
    os.makedirs(os.path.join(HERE, OUT_DIR), exist_ok=True)
    built = [n for n in names if build(n, cc)]
    failed = len(names) - len(built)

    if do_upload and built:
        if not upload(built):
            return 1
    if failed:
        print("%d of %d FAILED" % (failed, len(names)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
