#!/bin/bash
# HybridFrame video: PIL slides + ffmpeg (see render_video.py / README.md)
set -euo pipefail
cd "$(dirname "$0")"
python3 render_video.py
