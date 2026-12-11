"""Render the still of the 3D page (docs/viz, figure mode) used in the article.

Serves docs/viz on a local port, takes a headless Chrome screenshot of
index.html?fig=1&slope=..&t=..&pause=1 at twice the CSS resolution, trims the page margin and writes
a PNG (default: ../paper/figures/fig_viz.png if that folder exists, else out/fig_viz.png).

Run: uv run python tools/render_viz_figure.py [--slope 12] [--t 3] [--chrome google-chrome] [--out PATH]
"""

from __future__ import annotations

import argparse
import functools
import http.server
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

from PIL import Image, ImageChops

CODE = Path(__file__).resolve().parents[1]
VIZ = CODE / "docs" / "viz"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slope", type=float, default=12.0)
    ap.add_argument("--t", type=float, default=3.0, help="animation time of the still, s")
    ap.add_argument("--chrome", default=shutil.which("google-chrome") or shutil.which("chromium") or "chromium")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    paper = CODE.parent / "paper" / "figures"
    out = args.out or (paper / "fig_viz.png" if paper.is_dir() else CODE / "out" / "fig_viz.png")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    handler = functools.partial(Quiet, directory=str(VIZ))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/index.html?fig=1&pause=1&slope={args.slope:g}&t={args.t:g}"
    with tempfile.TemporaryDirectory() as tmp:
        shot = Path(tmp) / "shot.png"
        subprocess.run([args.chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--enable-unsafe-swiftshader",
                        "--use-angle=swiftshader", "--hide-scrollbars", "--force-device-scale-factor=2",
                        "--window-size=1200,1040", "--virtual-time-budget=8000", f"--user-data-dir={tmp}/prof",
                        f"--screenshot={shot}", url], check=True, capture_output=True)
        srv.shutdown()
        im = Image.open(shot).convert("RGB")
    bg = Image.new("RGB", im.size, im.getpixel((2, im.height - 2)))
    box = ImageChops.difference(im, bg).getbbox()
    if box:
        pad = 8
        im = im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height)))
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, dpi=(300, 300))
    print(f"written {out} ({im.width} x {im.height} px), {url}")


if __name__ == "__main__":
    main()
