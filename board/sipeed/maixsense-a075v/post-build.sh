#!/bin/sh
# post-build.sh for Sipeed MaixSense A075V
set -e

TARGET_DIR="$1"
BOARD_DIR="$(dirname $0)"

echo "Running post-build script for MaixSense A075V..."

# Remove unnecessary files from target
rm -f "$TARGET_DIR/usr/share/doc/"*
rm -f "$TARGET_DIR/usr/share/man/"*

# Ensure permissions on root ssh directory
mkdir -p "$TARGET_DIR/root/.ssh"

# Dropbear host keys are managed by dropbear package
# /etc/dropbear is a symlink to /var/run/dropbear, don't override it

echo "post-build done"
