#!/usr/bin/env bash
# prepare.sh - system preparation for sd15conv (Ubuntu 22.04). Run it ONCE: the 'mask' persists across reboots.
# systemd-oomd can kill the converter when RAM/swap gets tight, and UNet quantization uses swap.
# sd15conv.py checks at startup (preflight) that this has been done.
set -u
echo "Preparing everything..."
if ! command -v systemctl >/dev/null 2>&1; then
    echo "No systemctl (system without systemd): nothing to do."
    exit 0
fi
sudo systemctl mask --now systemd-oomd

echo "What is the state of systemd-oomd?"
active=$(systemctl is-active systemd-oomd)
enabled=$(systemctl is-enabled systemd-oomd)
echo "  is-active : ${active}"
echo "  is-enabled: ${enabled}"
if [ "${enabled}" = "masked" ] && [ "${active}" != "active" ]; then
    echo "OK: systemd-oomd is masked and inactive."
else
    echo "ERROR: expected 'masked' and not 'active'." >&2
    exit 1
fi
