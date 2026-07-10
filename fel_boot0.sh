#!/bin/bash
# FEL boot0 recovery: copies boot0 to SRAM via CPU to bypass BROM protection
# Writes unmodified boot0 to 0x22000 (FEL-writable), then copy stub moves it
# to 0x20000 and executes. Boot0 runs entirely unmodified.

XFEL="./xfel.sh"
BOOT0="spl-build/boot0_sdcard_sun8iw19p1.bin"
STUB="/tmp/copy_stub.bin"

set -e

# Build copy stub
arm-none-eabi-gcc -c -o /tmp/copy_stub.o /tmp/copy_stub.S 2>/dev/null
arm-none-eabi-objcopy -O binary /tmp/copy_stub.o "$STUB"

echo "[1/3] Writing boot0 to 0x22000 (FEL-writable SRAM)..."
$XFEL write 0x22000 "$BOOT0"

echo "[2/3] Writing copy stub to 0x2F000..."
$XFEL write 0x2F000 "$STUB"

echo "[3/3] Executing copy stub at 0x2F000..."
$XFEL exec 0x2F000

echo "Done. Boot0 should now be running from 0x20000."
echo "If successful, the device will boot its original firmware."
