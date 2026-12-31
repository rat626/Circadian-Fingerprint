"""Open the website on your own computer: python application/serve.py

Serves output/web at http://localhost:8000 (localhost so the microphone works)
and opens your browser. Ctrl+C to stop. Nothing is uploaded anywhere.
"""
import argparse
import functools
import http.server
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dir", default=str(ROOT / "output" / "web"))
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()

site = Path(args.dir)
if not (site / "data.js").exists():
    raise SystemExit(f"No website in {site}. Run run_pipeline.py first.")

handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
server = http.server.ThreadingHTTPServer(("localhost", args.port), handler)
url = f"http://localhost:{args.port}"
print(f"Serving {site} at {url}  (Ctrl+C to stop)")
threading.Timer(0.5, webbrowser.open, [url]).start()
try:
    server.serve_forever()
except KeyboardInterrupt:
    print("\nStopped.")
