# PS4 Controller over Bluetooth on Luckfox Pico Ultra W (RV1106)

A step-by-step guide based on a working setup: **Luckfox Pico Ultra W**, Buildroot image, **DualShock 4 (or DS4 clone)** controller.

---

## 0. Background

- The RV1106 chip has **no Bluetooth of its own**. The **Ultra W** board adds an **AIC8800DC** module (2.4 GHz WiFi 6 + Bluetooth 5.2).
  - WiFi runs over **SDIO** (`mmc1`, `aic8800_fdrv`).
  - Bluetooth runs over **UART** at **`/dev/ttyS1`**, attached with `hciattach`. UART1 is therefore taken by Bluetooth.
- WiFi and Bluetooth **share one radio**, which matters later (section 8).

### Check which board you have

```sh
cat /proc/device-tree/model; echo     # shows the IMAGE's name, not the hardware
lsmod | grep -i aic                   # aic8800_* loaded  -> Ultra W (has WiFi/BT)
ls /sys/class/net/                    # wlan0 present     -> Ultra W
```

> An Ultra W flashed with the plain "Ultra" image still reports `Luckfox Pico Ultra`. Trust `lsmod`/`wlan0`, not the model string.

### Controller identity (from this setup)

| Field | Value | Where it comes from |
|---|---|---|
| Name | `Wireless Controller` | `hcitool scan` |
| MAC address | `41:42:00:02:07:5B` | `hcitool scan` |
| BlueZ object path | `/org/bluez/hci0/dev_41_42_00_02_07_5B` | MAC with `_` |
| Vendor ID (VID) | `1356` = **0x054C** (Sony) | `[DeviceID]` in the `info` file |
| Product ID (PID) | `2508` = **0x09CC** (DualShock 4 v2) | `[DeviceID]` in the `info` file |
| Version | `256` = 0x0100 | `[DeviceID]` |
| Device class | `0x002508` (Peripheral, gamepad) | `Class=` in the `info` file |
| Bluetooth type | BR/EDR (classic), **not** BLE | `SupportedTechnologies=` |
| HID service UUID | `00001124-0000-1000-8000-00805f9b34fb` (HID) | `Services=` |
| PnP info UUID | `00001200-0000-1000-8000-00805f9b34fb` (Device ID) | `Services=` |
| Link key type | `Type=4` (Secure Simple Pairing, unauthenticated), `PINLength=0` | `[LinkKey]` |
| Connection | `> ACL ... handle 128 lm CENTRAL AUTH ENCRYPT` | `hcitool con` |
| Board BT address | `B8:41:D9:FE:64:E6` | `hciconfig -a` |

The `41:42:...` address suggests a DS4-compatible clone, although it reports Sony's VID and PID.

View all of it on the board:

```sh
cat /var/lib/bluetooth/*/41:42:00:02:07:5B/info
```

> The actual link key (`Key=...`) is left out on purpose. It's the secret that lets a device pose as your paired controller, so don't publish it. It's regenerated every time you re-pair.

---

## 1. Required kernel and BlueZ support

The stock image could **not** use a controller. Everything below must be enabled.

### Check on the board

```sh
zcat /proc/config.gz | grep -E "BT_HIDP|UHID|HID_SONY|HID_PLAYSTATION|JOYDEV"
/usr/libexec/bluetooth/bluetoothd -n -d 2>&1 | grep -iE "plugin.*(input|hog)"   # Ctrl+C after ~3 s
```

You need `CONFIG_BT_HIDP=y`, `CONFIG_UHID=y`, and `Loading input plugin` / `Loading hog plugin`.

Symptom when the BlueZ input plugin is missing:
`org.bluez.Error.NotAvailable: br-connection-profile-unavailable`

### Rebuild in the Luckfox SDK (on the PC)

```sh
./build.sh lunch            # choose Luckfox Pico Ultra W + Buildroot
./build.sh kernelconfig
./build.sh buildrootconfig
./build.sh                  # then flash output/image (SocToolKit / upgrade_tool)
```

**Kernel:**

```
CONFIG_BT_HIDP=y
CONFIG_UHID=y
CONFIG_INPUT_EVDEV=y
CONFIG_INPUT_JOYDEV=y
CONFIG_INPUT_FF_MEMLESS=y
CONFIG_HID_SONY=y           # optional: DS4 light bar, rumble, standard layout
```

**Buildroot:**

```
BR2_PACKAGE_DBUS=y
BR2_PACKAGE_BLUEZ5_UTILS=y
BR2_PACKAGE_BLUEZ5_UTILS_CLIENT=y
BR2_PACKAGE_BLUEZ5_UTILS_PLUGINS_HID=y    # <- the key one (input + hog plugins)
```

---

## 2. Bring Bluetooth up (manual)

```sh
rfkill unblock all                       # BT is soft-blocked at boot
hciconfig hci0 up
hciconfig -a                             # expect: UP RUNNING, HCI Version 5.2

rm -f /run/messagebus.pid                # only if dbus complains about a stale pid file
dbus-daemon --system --fork              # "Unknown username pulse" warning is harmless

/usr/libexec/bluetooth/bluetoothd &      # note: not in $PATH
```

Notes:
- `hciattach ... /dev/ttyS1` saying **"Device or resource busy"** means it's already attached at boot. Check `ls /sys/class/bluetooth/` (shows `hci0`).
- If `hci0` is ever **DOWN** (`Network is down (100)`), run `rfkill unblock all; hciconfig hci0 up` again.

---

## 3. Quirks of this image (important)

| Problem | Workaround |
|---|---|
| Interactive `bluetoothctl` prints nothing (even `show`, `exit`) | Don't use it for commands. Use `dbus-send`. |
| `bluetoothctl power on` -> `Unable to parse mandatory command arguments` | Same: use `dbus-send`. |
| Piped `bluetoothctl` commands are ignored | Same. |
| `bluetoothctl` **does** register an agent at startup | Keep one running in the background as the pairing agent (needed to save the link key). |
| A `dbus-send` scan stops as soon as the command exits | Use `hcitool scan` to find devices, `hcitool cc` to create the BlueZ device entry. |

Keep an agent alive:

```sh
pidof bluetoothctl >/dev/null || (sleep 999999 | bluetoothctl > /dev/null 2>&1 &)
```

---

## 4. Find the controller

Put the DS4 in pairing mode: hold **Share + PS** until the light **flashes fast**.

```sh
hcitool scan
#   41:42:00:02:07:5B   Wireless Controller     <- the DS4
```

Optional check of the radio and power state via D-Bus:

```sh
dbus-send --system --print-reply --dest=org.bluez /org/bluez/hci0 \
  org.freedesktop.DBus.Properties.Set string:org.bluez.Adapter1 string:Powered variant:boolean:true
dbus-send --system --print-reply --dest=org.bluez /org/bluez/hci0 \
  org.freedesktop.DBus.Properties.Get string:org.bluez.Adapter1 string:Powered   # boolean true
```

---

## 5. Pair, trust, connect (the method that works)

Controller in pairing mode first, then run immediately:

```sh
MAC=41:42:00:02:07:5B
DEV=/org/bluez/hci0/dev_41_42_00_02_07_5B      # MAC with underscores

# agent must be running, or the link key is NOT saved
pidof bluetoothctl >/dev/null || (sleep 999999 | bluetoothctl > /dev/null 2>&1 &)
sleep 2

# remove any old/half-paired entry
dbus-send --system --print-reply --dest=org.bluez /org/bluez/hci0 \
  org.bluez.Adapter1.RemoveDevice objpath:$DEV
sleep 1

# make BlueZ create the device entry, then pair
hcitool cc $MAC
sleep 1
dbus-send --system --print-reply --reply-timeout=60000 --dest=org.bluez $DEV org.bluez.Device1.Pair

# trust + connect
dbus-send --system --print-reply --dest=org.bluez $DEV \
  org.freedesktop.DBus.Properties.Set string:org.bluez.Device1 string:Trusted variant:boolean:true
dbus-send --system --print-reply --dest=org.bluez $DEV org.bluez.Device1.Connect
```

### Verify the pairing really happened

```sh
dbus-send --system --print-reply --dest=org.bluez $DEV \
  org.freedesktop.DBus.Properties.Get string:org.bluez.Device1 string:Paired     # boolean true
grep -A3 LinkKey /var/lib/bluetooth/*/41:42:00:02:07:5B/info                   # must show Key=
```

> **Lesson learned:** `Connect` can succeed **without** a real pairing (`Paired: false`, no `[LinkKey]`). It works once but **never reconnects**. Always pair with the agent running, and check for `Key=`.

---

## 6. Test the controller

```sh
cat /proc/bus/input/devices | grep -A4 "Wireless Controller"
ls /dev/input/
evtest                 # pick "Wireless Controller", press buttons / move sticks
```

Your program reads the same `/dev/input/eventX` (evdev API).

---

### Feed the MLP policy with `gamepad_blt`

On the PC, build with `make STATIC=1 build/gamepad_blt` using the Luckfox SDK toolchain. Copy the binary to `/root/rv1106_c/build/gamepad_blt` on the board and copy the project's `rv1106_c.sh` to `/root/rv1106_c/rv1106_c.sh`. Make the binary executable and add `. /root/rv1106_c/rv1106_c.sh` to the board user's `~/.profile`.

After logging in again, `cd /root/rv1106_c` starts the reader in the background and prints whether the controller is online. Run `build/gamepad_blt status` to check again or `tail -f /tmp/gamepad_blt.log` to watch connection changes. Press PS to connect the paired controller. The reader also retries the saved BlueZ device while disconnected and logs to `/tmp/gamepad_blt.log`.

Run the policy with `--command-source udp` and your usual `--model` argument. For example, on the board with the CPU model:

```sh
build/run_policy_mlp_cpu --model models/rbr1_3999_cpu --command-source udp
```

The reader sends `vx` from left-stick Y (up is positive) and `wz` from right-stick X (left is positive) to `127.0.0.1:9870`. Each byte value maps directly to a distinct command between −1 and +1, using the measured resting values of 127 for left-stick Y and 128 for right-stick X as zero. On the board's generic HID driver, right-stick X is `ABS_Z` and `ABS_RX` is a trigger. There is no input deadzone, ramp, or smoothing. The runner still applies the model's command bounds. A controller disconnect sends zero, and the runner's UDP timeout also zeros the commands if the reader exits unexpectedly.

Use `build/gamepad_blt raw` to inspect stick bytes and mapped commands without sending packets from the diagnostic. Press and release button 317 (`BTN_THUMBL`, as reported by `evtest`) or use Ctrl+C to stop the running policy. The runner sends a hold position and zero wheel speed. Press button 309 (`BTN_Z`) for `/root/wav/carhonk.wav` or button 308 (`BTN_WEST`) for `/root/wav/police.wav`. The reader plays these files through the onboard speaker via `aplay`. D-pad right and left (event code 16, `ABS_HAT0X`) raise and lower the speaker's `DAC LINEOUT` volume by two mixer levels per press. To regenerate them from the MP3 files on the board, run:

```sh
for clip in carhonk police; do
    ffmpeg -y -i "/root/wav/$clip.mp3" -ac 2 -ar 48000 -c:a pcm_s16le "/root/wav/$clip.wav"
done
```

---

## 7. Auto-reconnect and boot script

A DS4 reconnects **itself** when you press **PS**. The board just needs to be powered, connectable (`PSCAN`) and have the saved key. Check `hciconfig hci0` shows `UP RUNNING PSCAN`.

### Final boot script: `/etc/init.d/S99bt-controller`

It waits until Bluetooth and WiFi are fully up, then **restarts the Bluetooth stack cleanly**. That clean restart is what fixed the WiFi lag (section 8). Everything runs in the background, so boot isn't blocked.

```sh
cat > /etc/init.d/S99bt-controller << 'EOF'
#!/bin/sh
case "$1" in
  start)
    (
      # wait (max 60 s) for the BT chip and the WiFi connection
      for i in $(seq 60); do
        [ -e /sys/class/bluetooth/hci0 ] && ip addr show wlan0 | grep -q "inet " && break
        sleep 1
      done
      sleep 5

      # clean restart of the Bluetooth stack (fixes the WiFi lag)
      killall bluetoothctl bluetoothd 2>/dev/null
      sleep 1
      rfkill unblock all
      hciconfig hci0 up
      pidof dbus-daemon >/dev/null || { rm -f /run/messagebus.pid; dbus-daemon --system --fork; }
      /usr/libexec/bluetooth/bluetoothd &
      sleep 2
      dbus-send --system --dest=org.bluez /org/bluez/hci0 \
        org.freedesktop.DBus.Properties.Set string:org.bluez.Adapter1 string:Powered variant:boolean:true
      hciconfig hci0 pscan
      sleep 999999 | bluetoothctl > /dev/null 2>&1      # pairing agent
    ) > /dev/null 2>&1 < /dev/null &
    exit 0
    ;;
  stop)
    killall bluetoothctl bluetoothd 2>/dev/null
    ;;
esac
EOF
chmod +x /etc/init.d/S99bt-controller
```

After a reboot: wait about **30 s**, press **PS**, then check:

```sh
hcitool con                      # > ACL 41:42:... lm CENTRAL AUTH ENCRYPT
ping -c 5 <router-ip> | tail -2  # 0% loss, a few ms
```

Keys live in `/var/lib/bluetooth/`. If they're gone after a reboot, that folder is on a RAM filesystem and must be moved to persistent storage.

---

## 8. Troubleshooting: SSH/WiFi lags when the controller is connected

**Symptom:** after a reboot, connecting the controller made SSH over WiFi almost unusable.

**Measurements that identified it:**

```sh
# BT packet rate, CPU, WiFi quality, saved to a file (works even while SSH lags)
( sleep 15
  A=$(hciconfig hci0 | grep -o 'acl:[0-9]*' | head -1 | cut -d: -f2); sleep 5
  B=$(hciconfig hci0 | grep -o 'acl:[0-9]*' | head -1 | cut -d: -f2)
  echo "BT packets/sec: $(( (B - A) / 5 ))" > /tmp/diag.txt
  hcitool con >> /tmp/diag.txt
  top -b -n 1 | head -20 >> /tmp/diag.txt
  ping -c 10 <router-ip> | tail -2 >> /tmp/diag.txt ) &
cat /tmp/diag.txt   # read later
iw wlan0 link       # signal / channel
```

| | Bad state (after boot) | Good state (after clean BT restart) |
|---|---|---|
| BT packets/s | ~200 | ~200 |
| CPU idle | ~85 % | — |
| WiFi signal | -18 dBm (excellent) | same |
| Ping to router | **90 % loss, ~1073 ms** | **0 % loss, ~8 ms** |

**What was ruled out:** CPU load, weak signal or antenna, the hotspot (`hostapd`), the link role (already CENTRAL), the boot script itself, WiFi power-save, and `main.conf` (not present).

**Root cause:** the Bluetooth state left over from **boot ordering**. `bluetoothd` started before the chip and WiFi were fully settled, and the AIC8800 then shared airtime badly. A clean restart of `bluetoothd` afterwards fixes it.

**Manual fix** (if it ever happens again):

```sh
killall bluetoothctl bluetoothd; sleep 1
rfkill unblock all
hciconfig hci0 up
/usr/libexec/bluetooth/bluetoothd &
sleep 2
dbus-send --system --print-reply --dest=org.bluez /org/bluez/hci0 \
  org.freedesktop.DBus.Properties.Set string:org.bluez.Adapter1 string:Powered variant:boolean:true
hciconfig hci0 pscan
pidof bluetoothctl >/dev/null || (sleep 999999 | bluetoothctl > /dev/null 2>&1 &)
# then press PS on the controller
```

The boot script in section 7 does this automatically.

**If it ever comes back for good:** the dependable hardware fix is a USB Bluetooth dongle (for example an RTL8761B) in the USB-A port, which gives Bluetooth its own radio. Alternatively, use Ethernet for SSH.

---

## 9. Quick reference

| Task | Command |
|---|---|
| BT up? | `hciconfig hci0` -> `UP RUNNING PSCAN` |
| Connected? | `hcitool con` |
| Paired? Key saved? | `grep -A3 LinkKey /var/lib/bluetooth/*/<MAC>/info` |
| Input device? | `cat /proc/bus/input/devices` / `evtest` |
| WiFi healthy? | `ping -c 5 <router-ip> \| tail -2` |
| Re-pair | Section 5 (needed after pairing the DS4 with a PS4 or phone, since it remembers only one host) |
| Unblock BT | `rfkill unblock all` |

### Common errors

| Error | Meaning |
|---|---|
| `Device or resource busy` (hciattach) | `ttyS1` already attached at boot, nothing to do |
| `br-connection-profile-unavailable` | BlueZ built without the HID input plugin |
| `UnknownObject` on `Pair` | Device entry doesn't exist yet: put the controller in pairing mode, run `hcitool cc`, retry |
| `NoReply` on `Pair` | Timed out: use `--reply-timeout=60000`, make sure the agent runs |
| `Network is down (100)` | `hci0` is down: `rfkill unblock all; hciconfig hci0 up` |
| Pid file exists (dbus) | `rm -f /run/messagebus.pid` (it lives in RAM, harmless) |
