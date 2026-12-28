# Cross-build for the RV1106 (Luckfox Pico).
#
#   make                                  # Luckfox SDK toolchain (Buildroot, uClibc)
#   make CROSS_COMPILE=arm-linux-gnueabihf-   # Ubuntu image (glibc)
#   make CROSS_COMPILE=                   # native build on the board
#   make STATIC=1                         # static binary, no C library needed on the board
#
# Output: build/esp_link, build/gamepad, build/gamepad_blt, build/mpu9265, build/ping_all,
#         build/run_policy_mlp, build/run_policy_mlp_cpu, build/run_policy_gru_cpu, build/run_with_camera, build/run_with_camera_rl-cpu,
#         build/run_policy_gru_switch_cpu, build/run_policy_gru_npu,
#         build/run_policy_mlp_follow, build/run_policy_mlp_follow_alg, build/run_policy_gru_follow_alg,
#         build/camera_stream (always dynamically linked: they load librkaiq and librknnmrt)

CROSS_COMPILE ?= arm-rockchip830-linux-uclibcgnueabihf-
CC      := $(CROSS_COMPILE)gcc
CFLAGS  ?= -O2 -Wall -Wextra
CFLAGS  += -std=gnu11
CPPFLAGS += -Iinc
LDLIBS  += -lm -lpthread
ifeq ($(STATIC),1)
LDFLAGS += -static
endif

BUILD := build
# the runner in every run_policy program: MLP, GRU, NPU and LQR models (policy.type of policy.json)
POLICY_OBJS := $(addprefix $(BUILD)/,run_policy.o policy_config.o policy_json.o policy_mlp.o policy_lqr.o policy_log.o \
               policy_cpu.o policy_switch.o policy_drive.o policy_npu.o policy_rknn.o cpu_bench.o esp_link.o uart.o \
               gamepad.o mpu9265.o imu_calib.o spi.o)
# rknn_lib loads librknnmrt: with elf_loader in a static program, else with dlopen
ifeq ($(STATIC),1)
POLICY_BACKEND := $(BUILD)/rknn_lib_static.o $(BUILD)/elf_loader.o $(BUILD)/uclibc_compat.o
else
POLICY_BACKEND := $(BUILD)/rknn_lib.o
POLICY_LIBS := -ldl
endif

.PHONY: all clean camera-yolo
all: $(BUILD)/esp_link $(BUILD)/gamepad $(BUILD)/gamepad_blt $(BUILD)/mpu9265 $(BUILD)/ping_all \
     $(BUILD)/run_policy_mlp $(BUILD)/run_policy_mlp_cpu $(BUILD)/run_policy_gru_cpu $(BUILD)/run_policy_gru_switch_cpu $(BUILD)/run_policy_gru_npu $(BUILD)/run_with_camera $(BUILD)/run_with_camera_rl-cpu \
     $(BUILD)/run_policy_mlp_follow $(BUILD)/run_policy_mlp_follow_alg $(BUILD)/run_policy_gru_follow_alg $(BUILD)/camera_stream

# Loaded by the board's uClibc Python. Build with the Luckfox SDK compiler.
camera-yolo: $(BUILD)/run_with_camera $(BUILD)/run_with_camera_rl-cpu $(BUILD)/libcamera_yolo.so $(BUILD)/camera_yolo.py

$(BUILD)/libcamera_yolo.so: src/camera_yolo.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -shared $< -ldl -lm -o $@

$(BUILD)/camera_yolo.py: src/camera_yolo.py | $(BUILD)
	cp $< $@

# each tool: its main file + the library files it uses
$(BUILD)/esp_link: $(BUILD)/esp_link_main.o $(BUILD)/esp_link.o $(BUILD)/uart.o
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/gamepad: $(BUILD)/gamepad_main.o $(BUILD)/gamepad.o
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/gamepad_blt: $(BUILD)/gamepad_blt.o
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/mpu9265: $(BUILD)/mpu9265_main.o $(BUILD)/mpu9265.o $(BUILD)/imu_calib.o $(BUILD)/spi.o
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/ping_all: $(BUILD)/ping_all.o $(BUILD)/esp_link.o $(BUILD)/uart.o
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

RUNNERS := $(addprefix $(BUILD)/,run_policy_mlp run_policy_mlp_cpu run_policy_gru_cpu run_policy_gru_switch_cpu \
           run_policy_gru_npu)
$(RUNNERS): $(BUILD)/%: $(BUILD)/%.o $(POLICY_OBJS) $(POLICY_BACKEND)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) $(POLICY_LIBS) -o $@

$(BUILD)/run_with_camera_rl-cpu: $(BUILD)/run_with_camera_rl-cpu.o $(BUILD)/camera_launcher_cpu.o \
                                $(POLICY_OBJS) $(POLICY_BACKEND)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) $(POLICY_LIBS) -o $@

# CPU balance policy + camera, YOLO (NPU), ByteTrack and the follow model. dlopen needs the dynamic C library.
$(BUILD)/run_policy_mlp_follow: $(BUILD)/run_policy_mlp_follow.o $(BUILD)/camera_yolo.o $(POLICY_OBJS) $(BUILD)/rknn_lib.o
	$(CC) $(filter-out -static,$(LDFLAGS)) $^ $(LDLIBS) -ldl -o $@

# The same with follow_bus's image safe-zone algorithm (50 Hz) in place of the follow model.
$(BUILD)/run_policy_mlp_follow_alg: $(BUILD)/run_policy_mlp_follow_alg.o $(BUILD)/follow_alg.o $(BUILD)/camera_yolo.o $(POLICY_OBJS) $(BUILD)/rknn_lib.o
	$(CC) $(filter-out -static,$(LDFLAGS)) $^ $(LDLIBS) -ldl -o $@

# The same for the GRU balance models.
$(BUILD)/run_policy_gru_follow_alg: $(BUILD)/run_policy_gru_follow_alg.o $(BUILD)/follow_alg.o $(BUILD)/camera_yolo.o $(POLICY_OBJS) $(BUILD)/rknn_lib.o
	$(CC) $(filter-out -static,$(LDFLAGS)) $^ $(LDLIBS) -ldl -o $@

# Camera to a browser (MJPEG) and/or an .mkv, optionally YOLO + ByteTrack (--yolo). dlopen needs the dynamic C library.
$(BUILD)/camera_stream: $(BUILD)/camera_stream.o $(BUILD)/camera_yolo.o
	$(CC) $(filter-out -static,$(LDFLAGS)) $^ $(LDLIBS) -ldl -o $@

$(BUILD)/camera_launcher_cpu.o: src/run_with_camera.c $(wildcard inc/*.h inc/config/*.h) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DPOLICY_CPU_LAUNCHER -c $< -o $@

$(BUILD)/run_with_camera: $(BUILD)/run_with_camera.o $(BUILD)/policy_json.o
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(POLICY_OBJS): CFLAGS += -ffp-contract=off

$(BUILD)/rknn_lib_static.o: src/rknn_lib.c $(wildcard inc/*.h inc/config/*.h) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DPOLICY_STATIC_RKNN -c $< -o $@

$(BUILD)/%.o: src/%.c $(wildcard inc/*.h inc/config/*.h) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
