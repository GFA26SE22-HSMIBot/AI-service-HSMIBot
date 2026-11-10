#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
models_root="$repo_root/models"
pack_name="${MODEL_NAME:-antelopev2}"
[[ "$pack_name" == "antelopev2" ]] || { echo 'This installer currently supports MODEL_NAME=antelopev2.' >&2; exit 1; }
pack_root="$models_root/$pack_name"
archive="$(mktemp "${TMPDIR:-/tmp}/$pack_name.XXXXXX.zip")"
url="https://github.com/deepinsight/insightface/releases/download/model-zoo/$pack_name.zip"
expected_sha256='8e182f14fc6e80b3bfa375b33eb6cff7ee05d8ef7633e738d1c89021dcf0c5c5'
trap 'rm -f "$archive"' EXIT

mkdir -p "$models_root"
if [[ -f "$pack_root/scrfd_10g_bnkps.onnx" && -f "$pack_root/glintr100.onnx" ]]; then echo "$pack_name is already installed at $pack_root"; exit 0; fi
echo "Downloading official InsightFace $pack_name package..."
curl -fL --retry 3 "$url" -o "$archive"
actual_sha256="$(sha256sum "$archive" | awk '{print $1}')"
[[ "$actual_sha256" == "$expected_sha256" ]] || { echo "Model archive checksum mismatch: $actual_sha256" >&2; exit 1; }

tmp_dir="$(mktemp -d)"
trap 'rm -f "$archive"; rm -rf "$tmp_dir"' EXIT
unzip -q "$archive" -d "$tmp_dir"
detector="$(find "$tmp_dir" -name scrfd_10g_bnkps.onnx -print -quit)"
recognizer="$(find "$tmp_dir" -name glintr100.onnx -print -quit)"
[[ -n "$detector" && -n "$recognizer" ]] || { echo 'Archive is missing required ONNX files.' >&2; exit 1; }
mkdir -p "$pack_root"
cp "$detector" "$pack_root/scrfd_10g_bnkps.onnx"
cp "$recognizer" "$pack_root/glintr100.onnx"
echo "Installed $pack_name at $pack_root"
