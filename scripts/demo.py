import shutil
import argparse
import functools
import http.server
from pathlib import Path
from azocr import paths

PORT = 8766
MODELS = ["tiny2m-int8", "tiny1m-int8"]

parser = argparse.ArgumentParser(description="Serve the browser demo on this computer.")
parser.add_argument("--models", type=Path, default=paths.models_dir)
args = parser.parse_args()
demo_dir = paths.artifacts_dir / "demo"
demo_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(paths.root_dir / "demo" / "index.html", demo_dir / "index.html")
for name in MODELS:
    for suffix in [".onnx", ".json"]:
        shutil.copy(args.models / f"{name}{suffix}", demo_dir / f"{name}{suffix}")
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(demo_dir))
print(f"demo: open http://127.0.0.1:{PORT} in your browser (Ctrl+C here to stop)", flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler).serve_forever()
