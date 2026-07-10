#!/bin/bash
# Fetch proprietary firmware from a connected A075V device
# Requires: dbclient (Dropbear) and pexpect or sshpass
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BOARD_DIR="$(dirname "$SCRIPT_DIR")"
PROPRIETARY_DIR="$BOARD_DIR/proprietary"
DEVICE_IP="192.168.233.1"
SSH_USER="root"
SSH_PASS="root"
DBCLIENT="${DBCLIENT:-/tmp/opencode/dropbear-client/dropbear-2024.86/dbclient}"

echo "Fetching proprietary files from $DEVICE_IP..."

mkdir -p "$PROPRIETARY_DIR/maix_dist"
mkdir -p "$PROPRIETARY_DIR/usr_lib"
mkdir -p "$PROPRIETARY_DIR/modules"

# Define files to fetch
MAIX_DIST_FILES=(
    "testisp"
    "calibration.js"
    "calibration.wasm"
    "flashdump.bin"
    "json_decode"
    "keep_app.sh"
    "start_app.sh"
    "tutorial.ipynb"
    "stream.py"
    "calVolumes.py"
    "view16b.html"
    "viewdeep.html"
    "favicon.ico"
    "ArcballControls.js"
    "Lut.js"
    "OrbitControls.js"
    "lil-gui.module.min.js"
    "stats.module.js"
    "three.module.js"
)

# Eyesee/Allwinner libraries needed by testisp
USR_LIBS=(
    "libvenc_codec.so"
    "libvenc_base.so"
    "libvencoder.so"
    "libvdecoder.so"
    "libvideoengine.so"
    "libVE.so"
    "libMemAdapter.so"
    "libcdc_base.so"
    "libion.so"
    "liblog.so"
    "libglog.so.0.3.5"
)

# Camera kernel modules
MODULES=(
    "opn87xx_mipi.ko"
    "gc2145.ko"
    "vin_io.ko"
    "vin_v4l2.ko"
    "videobuf2-core.ko"
    "videobuf2-memops.ko"
    "videobuf2-dma-contig.ko"
    "videobuf2-v4l2.ko"
    "sensor_power.ko"
)

echo "Copying files from device (password: $SSH_PASS)..."
echo "Using Dropbear client: $DBCLIENT"

fetch_file() {
    local remote="$1"
    local local="$2"
    echo "  Fetching: $remote"
    python3 -c "
import pexpect
import sys
child = pexpect.spawn('$DBCLIENT -y $SSH_USER@$DEVICE_IP cat $remote', encoding='utf-8', timeout=30)
child.expect('password:')
child.sendline('$SSH_PASS')
with open('$local', 'wb') as f:
    try:
        data = child.read_nonblocking(size=10485760, timeout=10)
        if isinstance(data, str):
            data = data.encode('latin-1')
        f.write(data)
    except pexpect.TIMEOUT:
        pass
    except pexpect.EOF:
        pass
child.close()
" 2>/dev/null || true
}

for f in "${MAIX_DIST_FILES[@]}"; do
    fetch_file "/root/maix_dist/$f" "$PROPRIETARY_DIR/maix_dist/$f"
done

for lib in "${USR_LIBS[@]}"; do
    fetch_file "/usr/lib/$lib" "$PROPRIETARY_DIR/usr_lib/$lib"
done

for mod in "${MODULES[@]}"; do
    fetch_file "/lib/modules/4.9.118/$mod" "$PROPRIETARY_DIR/modules/$mod"
done

echo "Proprietary files fetched to: $PROPRIETARY_DIR"
echo ""
echo "NOTE: Verify files were downloaded correctly before building."
echo "  ls -la $PROPRIETARY_DIR/maix_dist/"
echo "  ls -la $PROPRIETARY_DIR/usr_lib/"
echo "  ls -la $PROPRIETARY_DIR/modules/"
