#!/bin/sh
# post-image.sh for Sipeed MaixSense A075V
# Assembles the final SD card image
set -e

BOARD_DIR="$(dirname $0)"
SCRIPT_DIR="$BOARD_DIR/scripts"
BUILD_DIR="$1"
BINARIES_DIR="$2"
HOST_DIR="$3"
PROPRIETARY_DIR="$BOARD_DIR/proprietary"
OUTPUT_DIR="$BINARIES_DIR"
ROOTFS_IMAGE="$BINARIES_DIR/rootfs.ext2"

echo "============================================"
echo "  Sipeed MaixSense A075V post-image script"
echo "============================================"
echo "Build dir: $BUILD_DIR"
echo "Binaries dir: $BINARIES_DIR"
echo "Host dir: $HOST_DIR"

# Check if proprietary firmware directory exists
if [ ! -d "$PROPRIETARY_DIR" ]; then
    echo "WARNING: Proprietary firmware directory not found at $PROPRIETARY_DIR"
    echo "The rootfs will not contain testisp or Eyesee libraries."
    echo "Place proprietary files in: $PROPRIETARY_DIR"
    echo ""
    echo "Required files:"
    echo "  - testisp binary"
    echo "  - libvenc_*.so, libVE.so, libMemAdapter.so, etc."
    echo "  - calibration.js, calibration.wasm"
    echo "  - Web UI assets (viewdeep.html, etc.)"
    echo ""
    echo "Skipping firmware assembly."
    exit 0
fi

echo "Proprietary firmware found. Assembling complete image..."

# Create full SD card image using genimage
# This needs genimage installed on the host
# genimage -c "$BOARD_DIR/genimage.cfg" \
#    --rootpath "$ROOTFS_IMAGE" \
#    --tmppath "$BUILD_DIR/genimage.tmp" \
#    --inputpath "$BINARIES_DIR" \
#    --outputpath "$OUTPUT_DIR"

echo "post-image done"
