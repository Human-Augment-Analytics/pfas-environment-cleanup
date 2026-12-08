#!/bin/sh
# Pinned bootstrap from the official Miniforge release inventory; Linux x86_64.
set -eu
test "$(uname -m)" = x86_64
curl -fL --retry 3 -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/download/24.11.3-2/Miniforge3-24.11.3-2-Linux-x86_64.sh
echo '65af53dad30b3fcbd1cb1d4ad62fd3a86221464754844544558aae3a28795189  /tmp/miniforge.sh' | sha256sum -c -
bash /tmp/miniforge.sh -b -p /opt/conda
rm /tmp/miniforge.sh
