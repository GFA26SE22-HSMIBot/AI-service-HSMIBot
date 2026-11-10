#!/usr/bin/env python3
"""Send one aligned Aurora 930 RGB/Depth/IR capture to the Pi AI service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8100/v1/faces/analyze-rgbd")
    parser.add_argument("--token", required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True, help="aligned 16-bit PNG, depth in millimetres")
    parser.add_argument("--ir", type=Path, required=True, help="aligned grayscale PNG/JPEG")
    args = parser.parse_args()

    boundary = "----hsmibot-rgbd-boundary"
    parts = []
    for name, path, content_type in (
        ("rgb", args.rgb, "image/jpeg"),
        ("depth", args.depth, "image/png"),
        ("ir", args.ir, "image/png"),
    ):
        parts += [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{path.name}\"\r\nContent-Type: {content_type}\r\n\r\n".encode(),
            path.read_bytes(), b"\r\n",
        ]
    parts.append(f"--{boundary}--\r\n".encode())
    request = Request(args.url, data=b"".join(parts), method="POST", headers={
        "Authorization": f"Bearer {args.token}",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    })
    with urlopen(request, timeout=15) as response:
        print(json.dumps(json.load(response), indent=2))


if __name__ == "__main__":
    main()
