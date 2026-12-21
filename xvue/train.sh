#!/bin/bash
set -euo pipefail
mkdir -p /data/models/download/logs
python -u /opt/xvue/adapter.py 2>&1 | tee -a /data/models/download/logs/run.log
