#!/usr/bin/env bash
# Usage: ./build.sh SakuraReversi.cpp SakuraReversi
set -euo pipefail
g++ -O2 -std=c++17 -o "$2" "$1"
echo "built with g++ -> $2"
