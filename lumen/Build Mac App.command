#!/bin/bash
# Double-click this file in Finder to build the Lumen Mac app and installer (.dmg) on this Mac.
cd "$(dirname "$0")" || exit 1
bash packaging/build_mac.sh
status=$?
echo
read -n 1 -s -r -p "Press any key to close this window."
exit $status
