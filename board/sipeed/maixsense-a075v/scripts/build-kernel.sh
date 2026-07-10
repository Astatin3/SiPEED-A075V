#!/bin/bash
# Build the Linux kernel for MaixSense A075V using the Tina SDK kernel source
# Output: zImage, modules, DTB
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BOARD_DIR="$(dirname "$SCRIPT_DIR")"
REPO_DIR="$(cd "$BOARD_DIR/../../.." && pwd)"
TINA_DIR="$REPO_DIR/tina-V83x"
KERNEL_DIR="$TINA_DIR/lichee/linux-4.9"
OUTPUT_DIR="$REPO_DIR/output/kernel"

if [ ! -d "$KERNEL_DIR" ]; then
    echo "Error: Kernel source not found at $KERNEL_DIR"
    echo "Have you cloned the Tina SDK submodules?"
    exit 1
fi

echo "Building kernel from $KERNEL_DIR"
echo "Output to $OUTPUT_DIR"

mkdir -p "$OUTPUT_DIR"

# Set up cross-compiler
CROSS_COMPILE_DIR="$REPO_DIR/tina-V83x/prebuilt/gcc/linux-x86/arm/toolchain-sunxi-musl"
export PATH="$CROSS_COMPILE_DIR/bin:$PATH"
export ARCH=arm
export CROSS_COMPILE=arm-openwrt-linux-muslgnueabi-
export QEMU_LD_PREFIX=/tmp/x86_64-sysroot

# Clean kernel build dir
cd "$KERNEL_DIR"

# Use the working kernel config
make distclean 2>/dev/null || true
make sun8iw19p1smp_defconfig
make -j$(nproc) zImage modules dtbs

# Copy outputs
cp arch/arm/boot/zImage "$OUTPUT_DIR/"
cp arch/arm/boot/dts/sun8iw19p1*.dtb "$OUTPUT_DIR/" 2>/dev/null || true
make INSTALL_MOD_PATH="$OUTPUT_DIR/modules" modules_install

echo ""
echo "Kernel build complete!"
echo "  zImage:  $(ls -lh $OUTPUT_DIR/zImage | awk '{print $5}')"
echo "  Modules: $(du -sh $OUTPUT_DIR/modules | cut -f1)"
ls "$OUTPUT_DIR/"*.dtb 2>/dev/null && echo "  DTBs:    found" || echo "  DTBs:    none"
