#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
models_root="$repo_root/models"
pack_root="$models_root/buffalo_sc"
archive="$(mktemp "${TMPDIR:-/tmp}/buffalo_sc.XXXXXX.zip")"
url='https://drive.usercontent.google.com/download?id=19I-MZdctYKmVf3nu5Da3HS6KH5LBfdzG&export=download&confirm=t'
trap 'rm -f "$archive"' EXIT

mkdir -p "$models_root"
if [[ -f "$pack_root/det_500m.onnx" && -f "$pack_root/w600k_mbf.onnx" ]]; then
  echo "buffalo_sc is already installed at $pack_root"
  exit 0
fi

echo 'Downloading official InsightFace buffalo_sc package...'
curl -fL --retry 3 "$url" -o "$archive"
if [[ ! -s "$archive" ]] || (( $(stat -c%s "$archive") < 1000000 )); then
  echo 'Download did not produce a valid model archive. Open the official link manually:' >&2
  echo 'https://drive.google.com/file/d/19I-MZdctYKmVf3nu5Da3HS6KH5LBfdzG/view' >&2
  exit 1
fi

tmp_dir="$(mktemp -d)"
trap 'rm -f "$archive"; rm -rf "$tmp_dir"' EXIT
unzip -q "$archive" -d "$tmp_dir"
detector="$(find "$tmp_dir" -name det_500m.onnx -print -quit)"
recognizer="$(find "$tmp_dir" -name w600k_mbf.onnx -print -quit)"
[[ -n "$detector" && -n "$recognizer" ]] || { echo 'Archive is missing required ONNX files.' >&2; exit 1; }
mkdir -p "$pack_root"
cp "$detector" "$pack_root/det_500m.onnx"
cp "$recognizer" "$pack_root/w600k_mbf.onnx"
echo "Installed buffalo_sc at $pack_root"
