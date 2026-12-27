"""把蒸馏学生导出为 ONNX（fp32 / fp16 / int8 动态量化）并核对数值与延迟。"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

import engine_path  # noqa
from engine_path import DATA
from distill import LipStudent
from cnvsr import VOCAB_SIZE


def build(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dilations = tuple(int(x) for x in str(cfg.get("dilations", "1,2,4,8,16")).split(","))
    model = LipStudent(cfg.get("width", 1.0), cfg.get("dim", 256), dilations, vocab=cfg.get("vocab_size", 4470))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, cfg


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--ckpt", type=Path, default=DATA / "student" / "student-v1.pt")
    cli.add_argument("--out-dir", type=Path, default=DATA / "student" / "export")
    cli.add_argument("--opset", type=int, default=17)
    args = cli.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg = build(args.ckpt)
    nparams = sum(p.numel() for p in model.parameters())
    fp32_path = args.out_dir / "student-fp32.onnx"
    dummy = torch.randn(1, 120, 88, 88)
    torch.onnx.export(
        model, dummy, str(fp32_path), input_names=["frames"], output_names=["logp"],
        dynamic_axes={"frames": {1: "T"}, "logp": {1: "T"}}, opset_version=args.opset,
        do_constant_folding=True, dynamo=False,
    )
    files = {"fp32": fp32_path.stat().st_size}
    print(f"torch params={nparams/1e6:.2f}M exported fp32 onnx {files['fp32']/1e6:.2f}MB", flush=True)

    try:
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic
        # fp16 conversion
        fp16 = onnx.load(str(fp32_path))
        from onnxconverter_common import float16  # type: ignore
        onnx.save(float16.convert_float_to_float16(fp16, keep_io_types=True), str(args.out_dir / "student-fp16.onnx"))
        files["fp16"] = (args.out_dir / "student-fp16.onnx").stat().st_size
    except Exception as exc:  # noqa: BLE001
        print(f"fp16 convert skipped: {exc}", flush=True)

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        int8_path = args.out_dir / "student-int8.onnx"
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
        files["int8"] = int8_path.stat().st_size
        print(f"int8 onnx {files['int8']/1e6:.2f}MB", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"int8 quantize skipped: {exc}", flush=True)

    import onnxruntime as ort
    x = torch.randn(1, 150, 88, 88)
    with torch.inference_mode():
        ref = model(x).numpy()
    report = {"params": nparams, "files_bytes": files, "ort": ort.__version__, "models": {}}
    for name in ("fp32", "fp16", "int8"):
        p = args.out_dir / f"student-{name}.onnx"
        if not p.is_file():
            continue
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        y = sess.run(None, {"frames": x.numpy()})[0]
        diff = float(np.abs(ref - y).max())
        times = []
        inp = np.random.randn(1, 125, 88, 88).astype(np.float32)
        for _ in range(8):
            t0 = time.perf_counter(); sess.run(None, {"frames": inp}); times.append((time.perf_counter() - t0) * 1000)
        report["models"][name] = {"max_abs_diff": diff, "ms_p50": round(float(np.median(times)), 1), "size_mb": round(files[name] / 1e6, 2)}
        print(json.dumps(report["models"][name], ensure_ascii=False), name, flush=True)
    (args.out_dir / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report -> {args.out_dir / 'export_report.json'}", flush=True)


if __name__ == "__main__":
    main()
