"""Fixed-shape author classification. Isolate each engine in its own process."""
import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from torch.nn.functional import pad

from pytorch_book.data import TextChunks, load_works, vocabulary
from pytorch_book.measurement import measure, synchronize, write_results
from pytorch_book.train import load_model

METHODS = ("eager", "inductor", "trt-fp32", "trt-fp16", "trt-int8")


def packages():
    versions = {}
    for name in ("torch-tensorrt", "tensorrt", "nvidia-modelopt"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def run_case(args, method, length):
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if method.startswith("trt") and not cuda:
        return dict(status="unsupported", reason="TensorRT requires an NVIDIA GPU")
    if cuda:
        torch.cuda.set_device(device.index or 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(11)
    model, state = load_model(args.checkpoint, device)
    model.eval()
    rows, names = load_works(args.data)
    if not model.cfg.labels or names != state["labels"] or vocabulary(rows) != state["vocab"]:
        raise ValueError("Expected a classifier trained on this corpus")
    if length > model.cfg.context:
        raise ValueError("Padded length exceeds classifier context")
    content = min(args.lengths)

    def chunks(split):
        return TextChunks(rows, split, state["vocab"], names, content, "classifier")

    def tensor(sample):
        ids = sample[0]
        return pad(ids, (0, length - len(ids))).unsqueeze(0).to(device)

    test = chunks("test")
    x = tensor(test[0])
    with torch.no_grad():
        reference = torch.stack([model(tensor(s))[0].float().cpu() for s in test])
    if not torch.isfinite(reference).all():
        raise ValueError("Non-finite reference")
    calibration_ms = 0
    if method.startswith("trt"):
        import torch_tensorrt
        if method == "trt-int8":
            import modelopt.torch.quantization as mtq
            train = chunks("train")
            indices = torch.randperm(len(train))[:128].tolist()

            @torch.no_grad()
            def calibrate(net):
                for i in indices:
                    net(tensor(train[i]))

            synchronize(device)
            begin = time.perf_counter()
            mtq.quantize(model, mtq.INT8_DEFAULT_CFG, forward_loop=calibrate)
            synchronize(device)
            calibration_ms = (time.perf_counter() - begin) * 1000

    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
        free_before = torch.cuda.mem_get_info(device)[0]
    synchronize(device)
    begin = time.perf_counter()
    if method == "inductor":
        ready = torch.compile(model, backend="inductor", dynamic=False)
    elif method.startswith("trt"):
        if method == "trt-fp16":
            model.half()
        ready = torch_tensorrt.compile(model, ir="dynamo", arg_inputs=[x],
                                       disable_tf32=True, min_block_size=1)
        if not any("run_on_acc" in name or "tensorrt" in type(m).__module__.lower()
                   for name, m in ready.named_modules()):
            raise RuntimeError("No TensorRT module detected. Inspect conversion logs.")
    else:
        ready = model
    synchronize(device)
    prepare_ms = (time.perf_counter() - begin) * 1000
    with torch.inference_mode():
        stats = measure(lambda: ready(x), device, args.warmup, args.repeats)
        if cuda:
            stats["device_free_drop_mib"] = (free_before - torch.cuda.mem_get_info(device)[0]) / 2**20
        out = torch.stack([ready(tensor(s))[0].float().cpu() for s in test])
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite logits")
    pred = out.argmax(1)
    labels = torch.tensor([s[1] for s in test])
    n = len(names)
    matrix = torch.bincount(labels*n + pred, minlength=n*n).reshape(n, n)
    f1 = 2 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return dict(status="ok", prepare_ms=prepare_ms, calibration_ms=calibration_ms,
                accuracy=(pred == labels).float().mean().item(), macro_f1=f1.mean().item(),
                confusion=matrix.tolist(), labels=names, test_count=len(test),
                changed_predictions=int((pred != reference.argmax(1)).sum()),
                max_abs_error=(out - reference).abs().max().item(), **stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint", default="runs/student-kd-11.pt")
    p.add_argument("--data", default="data/aozora.jsonl")
    p.add_argument("--lengths", nargs="+", type=int, default=[64, 128, 256])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--output", default="results/tensorrt.json")
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.lengths) < 1 or args.warmup < 0 or args.repeats < 1:
        p.error("Check lengths, warmup and repeats")
    if args.worker:
        method, length, path = args.worker
        try:
            result = run_case(args, method, int(length))
        except Exception as exc:
            result = dict(status="oom" if isinstance(exc, torch.cuda.OutOfMemoryError)
                          else "error", reason=f"{type(exc).__name__}: {exc}")
        Path(path).write_text(json.dumps(result))
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use --device cpu --methods eager for a smoke test.")
    settings = dict(vars(args), packages=packages(), content_length=min(args.lengths))
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for method in args.methods:
            for length in args.lengths:
                path = Path(folder) / f"case-{len(rows)}.json"
                process = subprocess.run([sys.executable, __file__, *sys.argv[1:],
                                          "--worker", method, str(length), str(path)])
                result = (json.loads(path.read_text()) if process.returncode == 0 and path.exists()
                          else dict(status="error", reason=f"Worker exited {process.returncode}"))
                rows.append(dict(method=method, length=length, batch=1, **result))
                print(method, length, result["status"], result.get("reason", ""))
                write_results(args.output, device, rows, settings)
    if any(r["status"] != "ok" for r in rows):
        sys.exit("Some cases did not complete. Inspect the saved results.")


if __name__ == "__main__":
    main()
