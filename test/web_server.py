import argparse, json, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import numpy as np
import torch
import engine_path  # noqa
from engine_path import DATA, HERE
import distill, optimize, preprocess, reader
import web_pipeline
from cnvsr import load_tokens
from prior import NGramPrior
from setup_models import CHECKPOINTS
HTML = HERE / "webui.html"; PRIOR_PATH = DATA / "prior" / "zh.ngram.json.gz"
LOCK = threading.Lock(); STATE = {}


def load_student(ckpt):
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dilations = tuple(int(x) for x in str(cfg.get("dilations", "1,2,4,8,16")).split(","))
    model = distill.LipStudent(cfg.get("width", 1.0), cfg.get("dim", 256), dilations,
                               vocab=cfg.get("vocab_size", 4470))
    model.load_state_dict(ck["state_dict"]); model.eval()
    model.arch = cfg.get("arch", "char")
    return model, ck.get("epoch")


def recognize(data, params):
    return web_pipeline.recognize(STATE, data, params)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, kind="application/json; charset=utf-8"):
        payload = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"): self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
        elif path == "/status":
            has_st = bool(STATE.get("students"))
            dev = "cpu" if has_st else str(STATE["model"].device)
            cal = STATE.get("calibration") or {}
            self._send(200, {"device": dev, "lm": STATE["lm"] is not None,
                             "prior": STATE["prior"] is not None,
                             "student": has_st, "models": list((STATE.get("students") or {}).keys()),
                             "calib_sentences": web_pipeline.CALIB_SENTENCES,
                             "calibration": {"gamma": cal.get("gamma"), "config": cal.get("config"), "cer": cal.get("cer"),
                                             "sentence_count": cal.get("sentence_count")} if cal else None})
        else: self._send(404, {"error": "not found"})

    def do_POST(self):
        route = urlparse(self.path).path
        if route not in ("/recognize", "/calibrate"):
            self._send(404, {"error": "not found"}); return
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= 60_000_000:
            self._send(400, {"error": "clip size invalid"}); return
        data = self.rfile.read(length); params = parse_qs(urlparse(self.path).query)
        with LOCK:
            fn = web_pipeline.calibrate if route == '/calibrate' else web_pipeline.recognize
            result = fn(STATE, data, params)
        self._send(200, result)

    def log_message(self, *a): pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = False   # Windows: 避免 SO_REUSEADDR 双重绑定抢连接
    daemon_threads = True


def main():
    cli = argparse.ArgumentParser(); cli.add_argument("--port", type=int, default=8000); cli.add_argument("--with-qwen", action="store_true")
    cli.add_argument("--adapt", type=Path, default=None, help="教师前端适配权重 safetensors（可选；默认冻结教师）")
    cli.add_argument("--student-ckpt", type=Path, default=None, help="用蒸馏学生检查点做网页推理（替换 284M 教师）")
    cli.add_argument("--students", nargs="*", default=None, help="多模型选项：key=ckpt 路径，例如 student=... student_viseme=... student_nasal=...")
    args = cli.parse_args()
    if (DATA / "web_calibration.json").is_file():
        try:
            STATE["calibration"] = json.loads((DATA / "web_calibration.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    if args.students or args.student_ckpt:
        students = {}
        if args.students:
            for item in args.students:
                k, v = item.split("=", 1)
                students[k] = load_student(v)
        if args.student_ckpt:
            students.setdefault("student", load_student(args.student_ckpt))
        tokens = load_tokens(CHECKPOINTS / "char_units.txt")
        STATE.update(model=None, lm=None, prior=None, students=students, tokens=tokens)
        if any(getattr(m, "arch", "char") == "syllable" for m, _ in students.values()):
            import syllable_lm as slm
            table = slm.build_table(tokens, DATA / "student" / "syllable_table.json")
            prior = NGramPrior.load(PRIOR_PATH) if PRIOR_PATH.is_file() else None
            STATE["syllable_table"] = table
            STATE["pinyin_converter"] = slm.PinyinConverter(prior, tokens, cache_path=DATA / "prior" / "pinyin_candidates.json") if prior else None
            STATE["prior"] = prior
        print(f"mode=student models={list(students.keys())}", flush=True)
    else:
        model, lm = reader.load("cpu", adapt=args.adapt)
        if not args.with_qwen: lm = None
        prior = NGramPrior.load(PRIOR_PATH) if PRIOR_PATH.is_file() else None
        STATE.update(model=model, lm=lm, prior=prior, students=None)
    try: server = Server(("127.0.0.1", args.port), Handler)
    except OSError as exc: raise SystemExit(f"端口 {args.port} 不可用（{exc}），换 --port 17890")
    print(f"打开 http://127.0.0.1:{args.port}", flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: server.shutdown()


if __name__ == "__main__":
    main()
