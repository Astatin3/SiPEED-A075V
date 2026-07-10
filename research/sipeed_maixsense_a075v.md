# Sipeed MaixSense A075V — Documentation & Resources

## Official Wikis & Product Pages

| Resource | URL | Description |
|---|---|---|
| MaixSense-A075V Wiki (English) | https://wiki.sipeed.com/hardware/en/maixsense/maixsense-a075v/maixsense-a075v.html | Main product wiki: user guide, interactive config, SSH, firmware update, Python SDK, ROS integration |
| MaixSense-A075V Wiki (Chinese) | https://wiki.sipeed.com/hardware/zh/maixsense/maixsense-a075v/maixsense-a075v.html | Chinese-language version of the product wiki |
| MetaSense-A075V Wiki (English) | https://wiki.sipeed.com/hardware/en/metasense/metasense-a075v/metasense-a075v.html | Alternate branding page (MetaSense), same hardware — includes ROS1/ROS2 package links |
| MaixSense Series Overview | https://wiki.sipeed.com/hardware/en/maixsense/index.html | Comparison table of A010 vs A075V with specs side-by-side |
| DFRobot Wiki: SEN0583 (MS-A075V) | https://wiki.dfrobot.com/sen0583/ | DFRobot product page with specs, SDK info, ROS support |
| DFRobot ROS2 Example Code | https://wiki.dfrobot.com/sen0583/docs/19842 | Example code guide for ROS2 point cloud publishing |

## Datasheets

| Resource | URL | Description |
|---|---|---|
| Official Datasheet (DFRobot CDN) | https://ws.dfrobot.com.cn/Fo3v9r5_EW0W3HgEGHZ7Z07ggN6s | Full PDF datasheet Rev 1.0 (2022-08-05) — key specs, dimensions, pinout, electrical characteristics |
| Official Datasheet (Kamami mirror) | https://download.kamami.pl/p1188239-dfrobot-sen0583%20datasheet.pdf | Same datasheet on Kamami.pl |

## SDK & Source Code

| Resource | URL | Description |
|---|---|---|
| Sipeed MaixSense_ROS (GitHub) | https://github.com/sipeed/MaixSense_ROS | Official ROS package for MaixSense RGBD/ToF sensors (A010 & A075V). Supports ROS1 (ros1 branch) and ROS2 |
| Python SDK (dl.sipeed.com) | https://dl.sipeed.com/shareURL/others/maixsense_example | Python SDK example files including tutorial notebook, stream.py, calVolumes.py |
| Sipeed Download Site — MetaSense_A075V SDK | https://dl.sipeed.com/shareURL/MetaSense/MetaSense_A075V/software/SDK | Official download directory for SDK files |
| Sipeed Download Site — MetaSense_A075V software | https://dl.sipeed.com/shareURL/MetaSense/MetaSense_A075V/software | Root directory for software downloads (firmware, SDK, ROS packages) |
| Python SDK — MEGA mirror | https://mega.nz/folder/A8g1Hb4J#WcuoqvbpasKlVB8-YEpWPA | MEGA cloud folder with large SDK/firmware files |

## Firmware

| Resource | URL | Description |
|---|---|---|
| Firmware Update Instructions (Wiki) | https://wiki.sipeed.com/hardware/en/maixsense/maixsense-a075v/maixsense-a075v.html#Firmware-Update | Instructions to replace file in `/root/maix_dist` directory |
| Firmware images (Sipeed download site) | https://dl.sipeed.com/shareURL/MetaSense/MetaSense_A075V/software | Download directory containing firmware images |

## ROS Integration

| Resource | URL | Description |
|---|---|---|
| ROS GitHub Repository | https://github.com/sipeed/MaixSense_ROS | Source repository with ROS1 (ros1 branch) and ROS2 (main branch) support |

## Driver Downloads

| Resource | URL | Description |
|---|---|---|
| Windows RNDIS Driver Install Guide | https://wiki.sipeed.com/hardware/en/maixsense/maixsense-a075v/install_drivers.html | Step-by-step guide to install the Windows RNDIS driver |
| RNDIS Driver INF | https://dl.sipeed.com/shareURL/MetaSense/MetaSense_A075V/software | The .inf driver file hosted alongside firmware/SDK |

## GitHub Repositories & Community

| Resource | URL | Description |
|---|---|---|
| sipeed/sipeed_wiki (GitHub) | https://github.com/sipeed/sipeed_wiki | Source repository for the entire Sipeed wiki, including all A075V markdown pages |
| Wiki source — English A075V page | https://github.com/sipeed/sipeed_wiki/blob/main/docs/hardware/en/maixsense/maixsense-a075v/maixsense-a075v.md | Raw markdown source for the English wiki page |
| Wiki source — Chinese A075V page | https://github.com/sipeed/sipeed_wiki/blob/main/docs/hardware/zh/maixsense/maixsense-a075v/maixsense-a075v.md | Raw markdown source for the Chinese wiki page |
| Wiki source — Driver install page | https://github.com/sipeed/sipeed_wiki/blob/main/docs/hardware/en/maixsense/maixsense-a075v/install_drivers.md | Raw markdown for the RNDIS driver installation guide |
| Issue #395 — A075V discussion | https://github.com/sipeed/sipeed_wiki/issues/395 | Community Q&A: Python SDK broken links, AT command query, ROS2 issues, firmware updates |

## Retail / Purchase

| Resource | URL | Description |
|---|---|---|
| Amazon US | https://www.amazon.com/Sipeed-MaixSense-Vision-Camera-MS-A075V/dp/B0BPSXTJ6J | Amazon listing for MS-A075V |

## Technical Specifications (compiled from datasheet & wiki)

| Parameter | Value |
|---|---|
| Processor | Cortex A7 @ 800 MHz + 0.4T NPU |
| Memory | 128 MB RAM + 128 MB ROM |
| TOF Resolution | 320 × 240 @ 30 fps (60 fps capable) |
| RGB Resolution | 1600 × 1200 @ 30 fps |
| TOF FOV | 55° (H) × 72° (V) |
| RGB FOV | 120° (H) |
| Depth Range | 0.15 – 1.5 m (up to 2 m) |
| Accuracy | ≤ 1% / ≤ 1 cm |
| Illumination | 940 nm VCSEL, 3 W |
| Interface | USB 2.0 Type-C, UART (1.25 mm connector) |
| Dimensions | 36 × 36 × 13.5 mm (excl. heatsink) |
| Operating Temp | −20 to +50 °C |
| Supply Voltage | 5 V (4.8–5.2 V), 1 A |
| Laser Safety | Class 1 (IEC 60825-1:2014) |
| OS | Linux (plug-and-play), Windows (RNDIS driver req.) |
| Default IP | http://192.168.233.1 |
| SSH Credentials | root / root |

> **Note:** No official schematic, PCB layout, or hardware design files (Gerber/Altium/Eagle/STEP) were found publicly available for the MaixSense A075V.
