#!/bin/bash
# Build boot0 (SPL) and u-boot for MaixSense A075V
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BOARD_DIR="$(dirname "$SCRIPT_DIR")"
REPO_DIR="$(cd "$BOARD_DIR/../../.." && pwd)"
OUTPUT_DIR="$REPO_DIR/output/boot"

echo "Building boot0 and u-boot..."

mkdir -p "$OUTPUT_DIR"

# Check if boot0 is already built in spl-build
SPL_DIR="$REPO_DIR/spl-build"
if [ -f "$SPL_DIR/nboot/boot0_sdcard_sun8iw19p1.bin" ]; then
    echo "Found boot0 binary in spl-build"
    cp "$SPL_DIR/nboot/boot0_sdcard_sun8iw19p1.bin" "$OUTPUT_DIR/boot0.bin"
else
    echo "Building boot0 from v83x-spl..."
    cd "$REPO_DIR/v83x-spl"
    make clean 2>/dev/null || true
    make CROSS_COMPILE=arm-none-eabi- p=sun8iw19p1
    cp nboot/boot0_sdcard_sun8iw19p1.bin "$OUTPUT_DIR/boot0.bin" 2>/dev/null || true
fi

# Build u-boot from lindenis-org source
UBOOT_DIR="$REPO_DIR/tina-V83x/lichee/brandy-2.0/u-boot-2018"
if [ -d "$UBOOT_DIR" ]; then
    echo "Building u-boot from $UBOOT_DIR..."
    cd "$UBOOT_DIR"
    make distclean 2>/dev/null || true
    export CROSS_COMPILE=arm-openwrt-linux-muslgnueabi-
    export QEMU_LD_PREFIX=/tmp/x86_64-sysroot
    PATH="$REPO_DIR/tina-V83x/prebuilt/gcc/linux-x86/arm/toolchain-sunxi-musl/bin:$PATH"
    make sun8iw19p1_defconfig
    make -j$(nproc)
    cp u-boot-sun8iw19p1.bin "$OUTPUT_DIR/" 2>/dev/null || true
    cp u-boot.bin "$OUTPUT_DIR/" 2>/dev/null || true
    echo "u-boot built."
else
    echo "U-Boot source not found at $UBOOT_DIR"
    echo "Checking lindenis-org alternative..."
    UBOOT_DIR2="$REPO_DIR/spl-build/lichee/brandy-2.0/u-boot-2018"
    if [ -d "$UBOOT_DIR2" ]; then
        echo "Building u-boot from $UBOOT_DIR2..."
        cd "$UBOOT_DIR2"
        make distclean 2>/dev/null || true
        export CROSS_COMPILE=arm-openwrt-linux-muslgnueabi-
        export QEMU_LD_PREFIX=/tmp/x86_64-sysroot
        PATH="$REPO_DIR/tina-V83x/prebuilt/gcc/linux-x86/arm/toolchain-sunxi-musl/bin:$PATH"
        make sun8iw19p1_defconfig
        make -j$(nproc)
        cp u-boot-sun8iw19p1.bin "$OUTPUT_DIR/" 2>/dev/null || true
        cp u-boot.bin "$OUTPUT_DIR/" 2>/dev/null || true
        echo "u-boot built."
    else
        echo "Error: no u-boot source found."
        exit 1
    fi
fi

echo ""
echo "Bootloader build complete!"
echo "  boot0: $(ls -lh $OUTPUT_DIR/boot0.bin 2>/dev/null | awk '{print $5}')"
echo "  u-boot: $(ls -lh $OUTPUT_DIR/u-boot*.bin 2>/dev/null | awk '{print $5}')"
