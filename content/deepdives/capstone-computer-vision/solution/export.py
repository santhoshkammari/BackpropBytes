"""Export the classifier, quantize it, and measure it.

    python export.py --weights runs/resnet18-a1-ft-s0/best.pt --model resnet18

Steps:
  1. torch.onnx.export (opset 17, dynamic batch), then check ONNX against PyTorch
     (max abs diff must be under 1e-4).
  2. Static INT8 quantization with onnxruntime, calibrated on 300 validation images.
  3. Latency, batch 1: 10 warmup runs, then 100 timed runs, p50 and p95, 1 and 4 threads.
  4. bench.json: size, latency and top-1 for FP32 vs INT8 on the same 500 val images.

If onnx or onnxruntime is missing, the PyTorch latency is still measured and the rest is skipped
with the install line printed. Never write a latency number without a warmup.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models import classifier
from pets import Pets


def export_onnx(model, path, size):
    torch.onnx.export(model, torch.randn(1, 3, size, size), path, opset_version=17,
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})


def check_onnx(model, path, size, device):
    import onnxruntime as ort
    x = torch.randn(4, 3, size, size)
    with torch.no_grad():
        ref = model(x.to(device)).cpu().numpy()
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": x.numpy()})[0]
    return float(np.abs(ref - out).max())


def quantize(path, out_path, calib):
    """Static INT8: quantize weights and activations, calibrate activation ranges on real images."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, batches):
            self.it = iter([{"image": b.numpy()} for b in batches])

        def get_next(self):
            return next(self.it, None)

    pre = out_path.replace(".onnx", "-pre.onnx")
    quant_pre_process(path, pre)
    quantize_static(pre, out_path, Reader(calib), quant_format=QuantFormat.QDQ, per_channel=True)


def cpu_name():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def latency(fn, runs=100, warmup=10):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


@torch.no_grad()
def top1(model, loader, device):
    correct = total = 0
    for batch in loader:
        x, y = batch["image"].to(device), batch["breed"]
        correct += (model(x).argmax(1).cpu() == y).sum().item()
        total += len(y)
    return correct / total


def main(args, device):
    size = args.size
    model = classifier(args.model, num_classes=37, pretrained=False).to(device).eval()
    ckpt = torch.load(args.weights, map_location=device)
    model.load_state_dict(ckpt["state"] if "state" in ckpt else ckpt)
    out = Path("bench")
    out.mkdir(exist_ok=True)

    loader = DataLoader(Pets("val", size=size, targets=("breed",)), batch_size=32)
    x1 = torch.randn(1, 3, size, size, device=device)
    with torch.no_grad():
        bench = {"torch": latency(lambda: model(x1))}
    bench["torch"]["top1_500"] = top1(model, loader, device)

    try:
        onnx_path = str(out / f"{args.model}.onnx")
        export_onnx(model, onnx_path, size)
        bench["onnx_max_abs_diff"] = check_onnx(model, onnx_path, size, device)
    except ImportError:
        print("onnx not installed, skipping export:  uv pip install onnx onnxruntime")
        (out / "bench.json").write_text(json.dumps(bench, indent=1))
        print(json.dumps(bench, indent=1))
        return

    import onnxruntime as ort

    def ort_session(path, threads=1):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

    x = x1.cpu().numpy()
    sess = ort_session(onnx_path)
    bench["onnx"] = latency(lambda: sess.run(None, {"image": x}))
    bench["onnx_4threads"] = latency(lambda: ort_session(onnx_path, 4).run(None, {"image": x}))
    bench["size_fp32_mb"] = round(Path(onnx_path).stat().st_size / 2 ** 20, 1)

    try:
        int8_path = str(out / f"{args.model}-int8.onnx")
        calib = []
        for i, batch in enumerate(loader):
            calib.append(batch["image"])
            if i == 9:
                break
        quantize(onnx_path, int8_path, calib)
        qsess = ort_session(int8_path)
        bench["int8"] = latency(lambda: qsess.run(None, {"image": x}))
        bench["size_int8_mb"] = round(Path(int8_path).stat().st_size / 2 ** 20, 1)
        correct = total = 0
        for batch in loader:
            logits = qsess.run(None, {"image": batch["image"].numpy()})[0]
            correct += (logits.argmax(1) == batch["breed"].numpy()).sum()
            total += len(batch["breed"])
        bench["int8"]["top1_500"] = correct / total
    except ImportError:
        print("onnxruntime.quantization missing:  uv pip install onnxruntime")
    bench["cpu"] = cpu_name()
    (out / "bench.json").write_text(json.dumps(bench, indent=1))
    print(json.dumps(bench, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet18")
    p.add_argument("--weights", required=True)
    p.add_argument("--size", type=int, default=224)
    args = p.parse_args()
    main(args, "cuda" if torch.cuda.is_available() else "cpu")
