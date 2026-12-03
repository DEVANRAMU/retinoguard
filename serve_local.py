"""Minimal localhost-only upload and DR grading page for a trained checkpoint."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from email.parser import BytesParser
from email.policy import default

import torch
from PIL import Image

from retinaguard.inference import GRADE_NAMES, load_grading_model, predict_grading


PAGE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RetinaGuard | Local image check</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f5;color:#19312d;font:16px/1.5 system-ui,Segoe UI,sans-serif}.wrap{max-width:760px;margin:8vh auto;padding:24px}.card{background:white;border:1px solid #dce7e3;border-radius:20px;padding:30px;box-shadow:0 12px 38px #183a3010}h1{margin:0 0 5px;font-size:30px}.muted{color:#60716c}.drop{display:block;margin:24px 0 14px;padding:30px;border:2px dashed #9eb8ae;border-radius:14px;text-align:center;background:#f8fbfa}.drop input{display:block;margin:14px auto 0;max-width:100%}button{border:0;border-radius:10px;background:#166b5b;color:white;font-weight:650;padding:12px 20px;cursor:pointer}button:disabled{opacity:.55;cursor:wait}.result{margin-top:24px}.row{margin:15px 0}.label{display:flex;justify-content:space-between}.track{height:10px;background:#e8eeec;border-radius:9px;overflow:hidden}.fill{height:100%;background:#24947c}.alert{padding:12px;border-radius:10px;background:#fff5df;color:#654900;font-size:14px}.error{color:#9c2727}img.preview{display:block;max-width:240px;max-height:240px;object-fit:contain;border-radius:12px;margin:16px auto}.small{font-size:13px}
</style><div class="wrap"><main class="card"><h1>RetinaGuard</h1><div class="muted">Local retinal image prediction · runs on this computer</div>
<form id="form"><label class="drop">Choose a retinal fundus image<input id="image" type="file" accept="image/*" required></label><button id="submit">Check image</button></form>
<div id="status" class="muted" role="status"></div><div id="out" class="result"></div>
<p class="alert">Research and educational use only. This model is not a medical device and cannot diagnose or guide treatment.</p>
<div class="muted small">Uploaded images are processed locally and are not saved by this page.</div></main></div>
<script>
const form=document.querySelector('#form'), file=document.querySelector('#image'), btn=document.querySelector('#submit'), status=document.querySelector('#status'), out=document.querySelector('#out');
form.onsubmit=async e=>{e.preventDefault();if(!file.files[0])return;btn.disabled=true;status.textContent='Analyzing on the local GPU…';out.innerHTML='';const fd=new FormData();fd.append('image',file.files[0]);try{const r=await fetch('/predict',{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw Error(d.error||'Prediction failed');out.innerHTML='<h2>Grade probabilities</h2>'+d.scores.map(x=>`<div class="row"><div class="label"><span>${x.grade}</span><strong>${(x.probability*100).toFixed(1)}%</strong></div><div class="track"><div class="fill" style="width:${(x.probability*100).toFixed(1)}%"></div></div></div>`).join('')+`<p class="muted small">Highest score: ${d.prediction}. Predictive entropy: ${d.predictive_entropy.toFixed(3)} · Mutual information: ${d.mutual_information.toFixed(3)}. These uncertainty values are not calibrated clinical confidence.</p>`;status.textContent='Prediction complete';}catch(e){status.textContent=e.message;status.className='error'}finally{btn.disabled=false}};
</script></html>'''


def make_handler(model, device, image_size):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 20 * 1024 * 1024:
                    raise ValueError("Choose an image smaller than 20 MB.")
                content_type = self.headers.get("Content-Type", "")
                message = BytesParser(policy=default).parsebytes(
                    (f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n").encode()
                    + self.rfile.read(length)
                )
                image_bytes = next((part.get_payload(decode=True) for part in message.iter_parts()
                                    if part.get_filename()), None)
                if not image_bytes:
                    raise ValueError("Select an image file first.")
                image = Image.open(BytesIO(image_bytes)).convert("RGB")
                scores, uncertainty = predict_grading(model, image, device, image_size, mc_samples=20)
                result = {
                    "scores": [{"grade": name, "probability": scores[name]} for name in GRADE_NAMES],
                    "prediction": max(scores, key=scores.get),
                    **uncertainty,
                }
                self._json(200, result)
            except Exception as exc:
                self._json(400, {"error": str(exc)})

        def _json(self, code, data):
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            print("[%s] %s" % (self.log_date_time_string(), fmt % args))

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="Defaults to the best APTOS checkpoint")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required; refusing to run inference on CPU.")
    checkpoint = Path(args.checkpoint) if args.checkpoint else None
    if checkpoint is None:
        candidates = sorted(Path("outputs/aptos2019/checkpoints").glob("best-*.ckpt"),
                            key=lambda p: p.stat().st_mtime, reverse=True)
        checkpoint = candidates[0] if candidates else None
    if checkpoint is None or not checkpoint.is_file():
        raise SystemExit("No trained APTOS checkpoint found yet. Start this page after training creates one.")
    device = torch.device("cuda:0")
    model, device = load_grading_model(str(checkpoint), device=device)
    print(f"Loaded {checkpoint} on {torch.cuda.get_device_name(device)}")
    print(f"Open http://127.0.0.1:{args.port} in your browser (local computer only). Ctrl+C stops the page.")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(model, device, args.image_size))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping local prediction page.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
