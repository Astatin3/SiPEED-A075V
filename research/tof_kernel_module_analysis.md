# TOF Kernel Module & Firmware Analysis — Sipeed MaixSense A075V

> Source: Live exploration via SSH on device at 192.168.233.1 (root/root)
> Kernel: `Linux sipeed 4.9.118 #3410 PREEMPT Mon Jan 9 01:34:54 UTC 2023 armv7l GNU/Linux`
> SoC: Allwinner V833 (`sun8iw19p1`)

---

## 1. System Overview

### Hardware Block Diagram

```
┌─────────────────────────────────────────────────────┐
│                 Allwinner V833 (sun8iw19p1)          │
│  ┌──────────┐  ┌──────────┐  ┌────────┐  ┌──────┐  │
│  │ Cortex-A7│  │ NPU      │  │ ISP    │  │ Video│  │
│  │ @1.2GHz  │  │ 0.4TOPS  │  │ Engine │  │ Codec│  │
│  └──────────┘  └──────────┘  └────────┘  └──────┘  │
│                                                      │
│  CSI/MIPI ─► sunxi_vin ─► V4L2 video devices        │
│  I2C-0/1/2/4 ─► sensor/PMIC control                 │
│  SPI1 ─► VCSEL driver (spidev1.1)                    │
│  G2D ─► 2D graphics accelerator                      │
└─────────────────────────────────────────────────────┘
          │
    ┌─────┴─────┐
    │           │
  opn87xx     gc2145
  (TOF)       (RGB)
  I2C addr    I2C addr
  0x3c        0x3c(mux)
```

### Partition Layout (eMMC)

| Partition  | Device    | Size    | Mount     | Purpose            |
|------------|-----------|---------|-----------|--------------------|
| bootlogo   | mmcblk0p1 | 3 MB    | —         | Splash screen      |
| cfg        | mmcblk0p2 | 5 MB    | /mnt/cfg  | Persistent config  |
| env        | mmcblk0p3 | 256 KB  | —         | U-Boot env         |
| boot       | mmcblk0p4 | 6 MB    | —         | Kernel             |
| rootfs     | mmcblk0p5 | 64 MB   | /         | Root filesystem     |
| UDISK      | mmcblk0p6 | 19 MB   | /mnt/UDISK| App data + overlay |

The `S99app` init script mounts `/dev/mmcblk0p6` (UDISK) over `/root/`, so `/root/maix_dist` is the application partition.

### Kernel Modules Loaded

| Module | Description | Depends |
|---|---|---|
| `opn87xx_mipi.ko` | TOF sensor driver (GPL, author: lwj) | vin_io |
| `gc2145.ko` | GalaxyCore 2MP RGB sensor driver | vin_io |
| `vin_v4l2.ko` | V4L2 video interface | vin_io, videobuf2_dma_contig |
| `vin_io.ko` | VIN I/O core (Allwinner) | — |
| `videobuf2_dma_contig.ko` | DMA-contiguous buffer allocator | — |
| `sensor_power.ko` | Sensor power management helpers | — |
| `8189fs.ko` | Realtek 8189 WiFi | — |
| `8723ds.ko` | Realtek 8723DS WiFi/BT | — |

All available but **not loaded** sensor modules:

| Module | Sensor |
|---|---|
| `gc2093_mipi.ko` | GC2093 1080p |
| `irs2381c_mipi.ko` | IRS2381C IR |
| `ov7251_mipi.ko` | OV7251 VGA global shutter |
| `ov9732_mipi.ko` | OV9732 720p |
| `sp2305_mipi.ko` | SP2305 |

---

## 2. TOF Kernel Module: `opn87xx_mipi.ko`

### Modinfo

```
module:     /lib/modules/4.9.118/opn87xx_mipi.ko
license:    GPL
description: A low-level driver for opn87xx tof sensors
author:     lwj
alias:      i2c:opn87xx_mipi
depends:    vin_io
intree:     Y
vermagic:   4.9.118 preempt mod_unload ARMv7 thumb2 p2v8
```

### Driver Architecture

The driver follows the Allwinner VIN (Video Input) sensor driver model:

```
                    ┌──────────────────┐
                    │  opn87xx_mipi    │
                    │  (V4L2 subdev)   │
                    │                  │
                    │ - I2C control    │
                    │ - MIPI CSI out   │
                    │ - Power mgmt     │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  sunxi_csi.0     │
                    │  (CSI interface)  │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  sunxi_mipi.0    │
                    │  (MIPI D-PHY)    │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  sunxi_isp.0     │
                    │  (ISP pipeline)  │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  sunxi_scaler.0-3│
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  vin_cap.0-3     │
                    │  (V4L2 capture)  │
                    │  /dev/video0-3   │
                    └──────────────────┘
```

### Key Driver Functions (from symbol table)

| Function | Purpose |
|---|---|
| `sensor_probe` | I2C probe, detect sensor via I2C readback |
| `sensor_init` | Initialize sensor registers |
| `sensor_s_stream` | Start/stop streaming (MIPI CSI) |
| `sensor_g_mbus_config` | Get media bus configuration |
| `sensor_enum_mbus_code` | Enumerate supported pixel formats |
| `sensor_enum_frame_size` | Enumerate frame sizes |
| `sensor_get_fmt` / `sensor_set_fmt` | Get/set pixel format and resolution |
| `sensor_g_ctrl` / `sensor_s_ctrl` | Get/set V4L2 controls |
| `sensor_g_parm` / `sensor_s_parm` | Get/set streaming parameters |
| `sensor_power` | Power on/off sequence |
| `sensor_reset` | Hardware reset |
| `sensor_ioctl` | Custom ioctls (for calibration etc.) |
| `sensor_cfg_req` | Configuration requests |

### Driver Dependencies on `vin_io`

From symbol references:
- `vin_set_mclk` — Set master clock to sensor
- `vin_set_mclk_freq` — Set MCLK frequency
- `vin_gpio_write` — Control sensor GPIOs (reset, power-down)
- `vin_gpio_set_status` — Configure GPIO direction
- `vin_set_pmu_channel` — Power management unit channel control
- `cci_lock` / `cci_unlock` — I2C CCI bus locking
- `cci_dev_init_helper` / `cci_dev_exit_helper` — I2C init/exit
- `cci_dev_probe_helper` / `cci_dev_remove_helper` — Probe/remove helpers

### I2C Communication

The driver uses `i2c_transfer` for register access with two helper functions visible:
- `i2c_write_a8_d8` — 8-bit address, 8-bit data write
- Contains 130+ register writes in the init sequence (`sensor_reg_init`)

### Pixel Format

From `strings`: **"Raw RGB Bayer"** — the TOF sensor outputs raw Bayer data that is processed by the Allwinner ISP into depth/IR/confidence maps.

### V4L2 Subdevice Hierarchy

```
v4l-subdev0:  opn87xx_mipi    (TOF sensor)
v4l-subdev1:  gc2145           (RGB sensor)
v4l-subdev2:  vin_cap.0        (TOF video capture 0)
v4l-subdev3:  vin_cap.1        (TOF video capture 1)
v4l-subdev4:  vin_cap.2        (RGB video capture 0)
v4l-subdev5:  vin_cap.3        (RGB video capture 1)
v4l-subdev6:  sunxi_csi.0      (CSI controller)
v4l-subdev7:  sunxi_csi.1
v4l-subdev8:  sunxi_mipi.0     (MIPI D-PHY receiver)
v4l-subdev9:  sunxi_isp.0      (ISP instance 0 — TOF)
v4l-subdev10: sunxi_h3a.0      (H3A statistics — TOF)
v4l-subdev11: sunxi_isp.1      (ISP instance 1 — RGB)
v4l-subdev12: sunxi_h3a.1      (H3A statistics — RGB)
v4l-subdev13: sunxi_scaler.0
v4l-subdev14: sunxi_scaler.1
v4l-subdev15: sunxi_scaler.2
v4l-subdev16: sunxi_scaler.3
```

---

## 3. Device Tree Configuration

### Sensor 0 — TOF (`opn87xx_mipi`)

| Property | Value |
|---|---|
| `compatible` | `allwinner,sunxi-sensor` |
| `device_type` | `sensor0` |
| `sensor0_mname` | `opn87xx_mipi` |
| `sensor0_pos` | `rear` |
| `status` | `okay` |

Device also has: `act_handle`, `flash_handle`, `clocks`, power supplies (`avdd`, `dvdd`, `iovdd`), GPIOs for `reset`, `pwdn`, `power_en`, I2C/TWI `cci_id`, MCLK config, ISP enable, flip controls.

### Sensor 1 — RGB (`gc2145`)

| Property | Value |
|---|---|
| `compatible` | `allwinner,sunxi-sensor` |
| `device_type` | `sensor1` |
| `sensor1_mname` | `gc2145` |
| `sensor1_pos` | `front` |
| `status` | `okay` |

### VIND (Video Input) Controller

```
compatible = "allwinner,sunxi-vin-media", "simple-bus";
```

Children:
- `csi@0`, `csi@1` — CSI interfaces
- `mipi@0` — MIPI D-PHY
- `isp@0`, `isp@1` — ISP instances
- `scaler@0-3` — Scaler instances
- `vinc@0-3` — VIN capture instances
- `sensor@0`, `sensor@1` — Sensor configuration nodes

---

## 4. I2C Bus Map

| Bus | Address | Device |
|---|---|---|
| i2c-0 | 0x33 | `UU` (claimed by kernel driver — likely PMIC or RTC) |
| i2c-1 | 0x3c | **opn87xx TOF sensor** (returns 0x4f from reg 0x00) |
| i2c-1 | 0x70 | Likely I2C bus mux or VCSEL driver (returns 0x12) |
| i2c-2 | — | Unused |
| i2c-4 | — | Unused |

The TOF sensor sits behind what appears to be an I2C mux at 0x70 (TCA9548A or similar), sharing the bus with the RGB sensor (gc2145).

---

## 5. Userspace Application: `testisp`

### Overview

`testisp` is the main userspace daemon (321 KB ARM binary, statically linked or with bundled libs). It is started by `keep_app.sh`, which also runs a watchdog on GPIO105.

### Binary Dependencies (shared libs from `/usr/lib/eyesee-mpp/`)

| Library | Purpose |
|---|---|
| `libmedia_mpp.so` | Allwinner Media Processing Platform |
| `libmpp_isp.so` | ISP library — raw → depth/IR/confidence processing |
| `libmpp_vi.so` | Video input library |
| `libmpp_vo.so` | Video output library |
| `libvideoengine.so` | Video engine (encoding/decoding) |
| `libvencoder.so` | Video encoder (H.264/H.265) |
| `libISP.so` | Low-level ISP algorithms |
| `libcedarx*.so` | CedarX multimedia framework |
| `libcivetweb.so` | Embedded HTTP server (CivetWeb) |
| `libion.so` | ION memory allocator |
| `libhwdisplay.so` | Hardware display |
| `libsmartlink.so` | Smart link library |

### Startup Sequence

1. `S99app` init script:
   - Mount `/dev/mmcblk0p6` (UDISK) over `/root/`
   - Generate MAC address from keygen
   - Run `json_decode` (parses `CameraParms.json`)
   - Run `keep_app.sh &`

2. `keep_app.sh`:
   - Export `LD_LIBRARY_PATH` including `/usr/lib/eyesee-mpp`
   - Export GPIO105 as output (watchdog heartbeat — toggles 1/0)
   - Launch `testisp` with stdout/stderr → `testisp.log`
   - Monitor process every ~4 seconds, restart if crashed
   - After 8 consecutive crashes, trigger `factory.sh` (factory reset)
   - Monitor `/tmp/sync` file — if unchanged for 4+ seconds, assume hang and restart

3. `testisp`:
   - Initialize I2C bus (`/dev/i2c-%d`)
   - Parse `flashdump.bin` (1 MB calibration data)
   - Open `/dev/video0` (TOF) @ 328×744 raw format, 30 fps, 3 buffers
   - Open `/dev/video2` (RGB) @ 800×600, 3 buffers
   - Initialize Allwinner ISP (`sw_isp_driver_init`, `sw_isp_sensor_init`, `sw_isp_slave_mode`)
   - Open `/dev/spidev1.1` (VCSEL/laser driver)
   - Open `/dev/g2d` (2D accelerator)
   - Start HTTP server on port 80
   - Read config from `/mnt/cfg/CameraParms.json`

### Video Device Usage

| Device | Resolution | Format | Purpose |
|---|---|---|---|
| `/dev/video0` | 328 × 744 | Raw Bayer (V4L2_PIX_FMT_SBGGR10? ) | TOF sensor readout |
| `/dev/video2` | 800 × 600 | MJPEG or YUV | RGB camera |

### HTTP API Endpoints

From the Python SDK and binary strings:

| Endpoint | Method | Purpose |
|---|---|---|
| `/getdeep` | GET | Get next frame (TOF depth + IR + status + RGB) |
| `/set_cfg` | POST | Set frame configuration (mode, resolution, exposure) |

### Frame Binary Protocol

Every frame returned via HTTP has this structure:

```
Offset  Size  Field
─────────────────────────────────────
0       8     frame_id (uint64 LE)
8       8     timestamp_ms (uint64 LE)
16      1     trigger_mode
17      1     deep_mode (0=16bit, 1=8bit)
18      1     deep_shift
19      1     ir_mode (0=16bit, 1=8bit)
20      1     status_mode (0=16bit, 1=2bit, 2=8bit)
21      1     status_mask
22      1     rgb_mode (0=raw, 1=JPEG)
23      1     rgb_res
24      4     expose_time (int32 LE)
───────────────────────────────────── Frame config header (12 bytes)
28      4     depth_data_size (int32 LE)
32      4     rgb_data_size (int32 LE)
36      N     Depth image (320×240, uint16 or uint8)
36+N    M     IR image (320×240, uint16 or uint8)
36+N+M  P     Status/confidence image (variable per status_mode)
        Q     RGB image (JPEG or raw)
```

### Shared Memory Sync

`testisp` writes to `/tmp/sync` periodically as a health indicator. `keep_app.sh` checks if `/tmp/sync` has been updated within the last ~4 seconds — if not, it kills and restarts `testisp`.

---

## 6. Sensor Details

### TOF Sensor: `OPN8008AD` (from flashdump string)

The flashdump calibration data starts with the identifier **`OPN8008AD`**. This is the TOF sensor module model number.

Calibration data (1 MB = `flashdump.bin`):
- Contains 1217 readable strings
- First record: model `OPN8008AD`
- Second record: date `221028173226` (2022-10-28 17:32:26)
- Third record: serial/lot `9V572A2AS09232`
- Rest is binary calibration for: lens distortion correction, temperature compensation, per-pixel offset/gain, VCSEL power calibration

### RGB Sensor: `gc2145` (GalaxyCore)

- 2 MP (1600×1200 max, 800×600 in operation)
- Standard color sensor for RGB overlays on depth data

### VCSEL Driver

- 940 nm VCSEL, 3 W illumination
- Controlled via `/dev/spidev1.1` (SPI bus)
- Likely uses a dedicated laser driver IC controlled by testisp

---

## 7. GPIO Map

| GPIO | Function | State |
|---|---|---|
| GPIO105 | Watchdog heartbeat (keep_app.sh toggles) | Output, hi |
| GPIO107 | Unknown | Input, hi |
| GPIO115 | PHY reset | Input, lo |
| GPIO141 | WLAN regulator | Output, hi |
| GPIO166 | SD card detect | Input, hi |

---

## 8. Boot Sequence

1. **U-Boot** (2018.05, 2021-05-31)
   - Loads kernel from mmcblk0p4
   - Kernel cmdline: `console=ttyS0,115200 loglevel=0 root=/dev/mmcblk0p5 rootwait`
   - SoC: `sun8iw19p1` (confirmed by `androidboot.hardware`)

2. **Kernel** (4.9.118, PREEMPT)
   - Loads modules via `rc.modules` (currently minimal — wifi modules only)
   - Most modules are built-in: VIN, ISP, V4L2, I2C, SPI

3. **Init** (`/pseudo_init` → OpenWrt-style init)
   - `rcS` → mounts filesystems, runs init scripts
   - `S99app` → mounts UDISK over `/root`, starts `keep_app.sh`

4. **Application**
   - `keep_app.sh` starts `testisp` which initializes the full TOF pipeline

---

## 9. Key Source Files for Custom Firmware

To build open-source firmware, these are the critical components to either reimplement or extract:

| Component | Location | Status |
|---|---|---|
| `opn87xx_mipi.ko` (GPL) | `/lib/modules/4.9.118/` | Source not found on device |
| `vin_io.ko` + `vin_v4l2.ko` | Built into kernel | Allwinner GPL, source in BSP |
| `testisp` binary | `/root/maix_dist/testisp` | Closed-source, API documented via SDK |
| `flashdump.bin` (calibration) | `/root/maix_dist/flashdump.bin` | Per-unit calibration data (1 MB) |
| Python SDK | See `research/sipeed_maixsense_a075v.md` | Documents HTTP protocol |
| ISP libraries | `/usr/lib/eyesee-mpp/libmpp_isp.so` etc. | Closed-source Allwinner libs |
| Device tree | `/proc/device-tree` | Reconstructable from `/proc` |
| CameraParms.json config | `/mnt/cfg/CameraParms.json` | Currently empty |

---

## 10. TOF Data Processing Pipeline Summary

```
                    ┌─────────────────────────────────────┐
                    │         opn87xx TOF Sensor            │
                    │  Raw 12/10-bit phase data             │
                    │  328 × 744 raw Bayer readout          │
                    └─────────────┬─────────────────────────┘
                                  │ MIPI CSI-2
                    ┌─────────────▼─────────────────────────┐
                    │      sunxi_isp (Allwinner ISP)         │
                    │  Performs:                             │
                    │  • Demosaicing (Bayer → RGB)           │
                    │  • Phase computation (4-phase)         │
                    │  • Depth = c × Δφ / (4π × f_mod)       │
                    │  • IR amplitude extraction              │
                    │  • Confidence/status map                 │
                    │  • Temperature compensation             │
                    └─────────────┬─────────────────────────┘
                                  │ V4L2 buffer
                    ┌─────────────▼─────────────────────────┐
                    │         testisp (userspace)             │
                    │  Receives: 320×240 depth + IR + status  │
                    │  • Applies calibration from flashdump   │
                    │  • Converts to mm (raw / 4)             │
                    │  • Encodes RGB (JPEG via hw encoder)    │
                    │  • Serves via HTTP (port 80)            │
                    │  • Optional video encoding (H.264/H.265)│
                    └─────────────────────────────────────────┘
```
