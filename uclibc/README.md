The board's C library (uClibc-ng 1.0.31): headers and link files, used by `build.py` for programs that load the
board's own libraries (librkaiq, librknnmrt), which a static program cannot do.

Copied unchanged from the public Luckfox SDK, github.com/LuckfoxTECH/luckfox-pico,
tools/linux/toolchain/arm-rockchip830-linux-uclibcgnueabihf (sysroot, and lib/gcc/.../8.3.0 for crtbegin.o, crtend.o
and libgcc.a).
