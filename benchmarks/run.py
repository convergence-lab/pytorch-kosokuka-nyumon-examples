"""Run chapter experiments. Output one CSV and one JSON per invocation."""

import argparse
import copy
import tempfile
import warnings
from contextlib import nullcontext
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from pytorch_book.data import TextChunks, collate, load_works
from pytorch_book.measurement import measure, write_results
from pytorch_book.model import Config, Transformer, attention
from pytorch_book.train import evaluate, load_model, objective


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
BACKENDS = {"math": SDPBackend.MATH, "flash": SDPBackend.FLASH_ATTENTION,
            "efficient": SDPBackend.EFFICIENT_ATTENTION}


def record(args, device, fn, **kwargs):
    return measure(fn, device, args.warmup, args.repeats, **kwargs)


def annotate(row, fn, args, device):
    if not args.profile:
        return
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as trace:
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    kernels = [e.name for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    row["cuda_events"] = len(kernels)
    row["attention_ops"] = sorted({e.key for e in trace.key_averages() if "attention" in e.key})
    suffix = "_".join(str(row[k]) for k in ("method", "length", "batch") if k in row)
    trace.export_chrome_trace(str(Path(args.output).with_suffix(f".{suffix}.trace.json")))


def attention_case(args, device, method, length):
    row = dict(method=method, length=length, batch=args.batch, precision=args.precision)
    if device.type != "cuda" and method in {"flash", "efficient"}:
        return [dict(row, status="unsupported", reason="CUDA experiment")]
    if method in BACKENDS and method != "math" and not torch.backends.cuda.is_built():
        return [dict(row, status="unsupported", reason="PyTorch lacks CUDA support")]
    dtype = DTYPES[args.precision]
    inputs = tuple(torch.randn(args.batch, 6, length, 64, device=device, dtype=dtype,
                               requires_grad=True) for _ in range(3))

    def apply(*qkv):
        return attention(*qkv, causal=True, naive=method == "naive")

    kernel = torch.compile(apply, **({"backend": args.compile_backend} if args.compile_backend else {})) if method == "compiled" else apply
    ctx = sdpa_kernel(BACKENDS[method]) if method in BACKENDS else nullcontext()
    with ctx, warnings.catch_warnings(record=True) as notices:
        try:
            def setup_backward():
                for tensor in inputs:
                    tensor.grad = None
                return (kernel(*inputs),)

            with torch.no_grad():
                forward = record(args, device, lambda: kernel(*inputs))
            backward = record(args, device, lambda y: y.sum().backward(), setup=setup_backward)
            if length <= args.validate_length:
                with sdpa_kernel(SDPBackend.MATH):
                    reference = F.scaled_dot_product_attention(
                        *(t.float() for t in inputs), is_causal=True,
                    )
                actual = kernel(*inputs)
                tol = 0.002 if dtype == torch.float16 else 0.02 if dtype == torch.bfloat16 else 0.0001
                torch.testing.assert_close(actual.float(), reference, rtol=tol, atol=tol)
                got = torch.autograd.grad(actual.float().sum(), inputs)
                want = torch.autograd.grad(reference.sum(), inputs)
                for actual_grad, ref_grad in zip(got, want):
                    torch.testing.assert_close(actual_grad, ref_grad, rtol=3 * tol, atol=3 * tol)
                del got, want, actual, reference
            annotate(row, lambda: kernel(*inputs), args, device)
        except torch.OutOfMemoryError as error:
            return [dict(row, status="oom", reason=str(error))]
        except RuntimeError as error:
            if method not in {"flash", "efficient"} or not any(
                marker in str(error).lower() for marker in ("no available kernel", "no viable backend")
            ):
                raise
            return [dict(row, status="unsupported", reason=str(error),
                         warnings=[str(w.message) for w in notices])]
    return [dict(row, status="ok", phase="forward", **forward),
            dict(row, status="ok", phase="backward", **backward)]


def shape_case(args, device, method, length, batch, scenario):
    size = (48, 3, 2) if args.tiny else (384, 6, 6)
    torch.manual_seed(args.seed)
    config = Config(260, 4, *size, max(length, 16), naive=method == "naive",
                    checkpointing=method == "checkpoint")
    model = Transformer(config).to(device)
    compile_mode = method.removeprefix("compile-") if method.startswith("compile-") else None
    compiled = method in {"compiled", "dynamic", "combined"} or compile_mode is not None
    forward = torch.compile(
        model, dynamic=method == "dynamic", mode=compile_mode,
        **({"backend": args.compile_backend} if args.compile_backend else {}),
    ) if compiled else model
    optimizer = torch.optim.AdamW(model.parameters(), fused=device.type == "cuda" and method == "combined")
    dtype = DTYPES[method] if method in DTYPES else (
        torch.bfloat16 if method == "combined" and device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    row = dict(method=method, batch=batch, length=length, precision=str(dtype))
    if dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return dict(row, status="unsupported", reason="bf16 GPU support required")
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    variants = [length, max(1, length // 2)] if scenario == "compile" and args.vary_shapes else [length]
    xs = [torch.randint(1, 260, (batch, l), device=device) for l in variants]
    y = torch.arange(batch, device=device) % 4
    loss_scale = batch

    def step(ids, labels):
        optimizer.zero_grad(set_to_none=True)
        microbatch = args.microbatch if method == "accumulate" else batch
        for chunk, target in zip(ids.split(microbatch), labels.split(microbatch)):
            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                prediction = forward(chunk)
                loss = objective(prediction, target) / loss_scale
            scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    try:
        if method == "tf32":
            torch.set_float32_matmul_precision("high")
        perf = record(args, device, lambda: [step(ids, y) for ids in xs])
        tokens = batch * sum(variants)
        row.update(status="ok", tokens_per_second=tokens / (perf["median_ms"] / 1000), **perf)
        annotate(row, lambda: step(xs[0], y), args, device)
    except torch.OutOfMemoryError as error:
        row.update(status="oom", reason=str(error))
        if args.memory_snapshot and device.type == "cuda":
            torch.save(torch.cuda.memory_snapshot(), Path(args.output).with_suffix(".snapshot.pt"))
    finally:
        if method == "tf32":
            torch.set_float32_matmul_precision("highest")
    return row


def overhead(args, device):
    x = torch.randn(args.batch, args.lengths[0], device=device)
    loop = lambda: torch.stack([F.gelu(row + 1) for row in x])
    vector = lambda: F.gelu(x + 1)
    torch.testing.assert_close(loop(), vector())
    rows = [dict(method=name, status="ok", batch=args.batch, length=x.size(1),
                 **record(args, device, fn))
            for name, fn in [("loop", loop), ("vector", vector),
                             ("repeated_item", lambda: [row.sum().item() for row in x]),
                             ("single_transfer", lambda: x.sum(dim=1).cpu())]]
    if device.type == "cuda":
        pageable = x.cpu()
        pinned = pageable.pin_memory()
        dest = torch.empty_like(x)
        for name, source, async_copy in [("pageable", pageable, False), ("pinned", pinned, True)]:
            rows.append(dict(method=name, status="ok", **record(
                args, device, lambda: dest.copy_(source, non_blocking=async_copy))))
    return rows


@torch.inference_mode()
def generate(model, ids, steps, cache=None, decode=None):
    tokens = [ids]
    positions = torch.arange(ids.size(1), device=ids.device)
    logits = model(ids) if cache is None else model(ids, cache, positions)
    next_id = logits[:, -1:].argmax(-1)
    tokens.append(next_id)
    for i in range(1, steps):
        if cache is None:
            logits = model(torch.cat(tokens, dim=1))
        else:
            logits = decode(next_id, cache, positions[-1:] + i)
        next_id = logits[:, -1:].argmax(-1)
        tokens.append(next_id)
    return torch.cat(tokens, dim=1)


@torch.inference_mode()
def inference(args, device):
    model, state = load_model(args.checkpoints[0], device)
    model.eval()
    if model.cfg.labels:
        raise ValueError("inference benchmark requires a language model")
    if args.prompt:
        prompt_ids = [state["vocab"].get(char, 1) for char in args.prompt]
        ids = torch.tensor([prompt_ids] * args.batch, device=device)
    else:
        ids = torch.randint(2, model.cfg.vocab, (args.batch, args.lengths[0]), device=device)
    characters = {index: char for char, index in state["vocab"].items()}
    variants = [("no_cache", None), ("cache", model)]
    if args.with_compile:
        variants.append(("cache_compiled", torch.compile(
            model, **({"backend": args.compile_backend} if args.compile_backend else {})
        )))
    rows = []
    for steps in args.generation_steps:
        if ids.size(1) + steps > model.cfg.context:
            raise ValueError("prompt length + generated tokens exceeds model context")
        reference = generate(model, ids, steps)
        for method, decode in variants:
            setup = None if decode is None else lambda: (model.new_cache(
                args.batch, ids.size(1) + steps),)
            def invoke(cache=None):
                return generate(model, ids, steps, cache, decode)
            perf = record(args, device, invoke, setup=setup)
            actual = invoke(*(setup() if setup else ()))
            agreement = (actual == reference).float().mean().item()
            def prefill(cache=None):
                logits = model(ids) if cache is None else model(
                    ids, cache, torch.arange(ids.size(1), device=device))
                return logits[:, -1:].argmax(-1)
            ttft = record(args, device, prefill, setup=setup)
            rows.append(dict(method=method, status="ok", length=ids.size(1), batch=args.batch,
                             generated=steps, agreement=agreement, ttft_ms=ttft["median_ms"],
                             continuation="".join(characters.get(i, "�") for i in
                                                  actual[0, ids.size(1):].tolist()),
                             tokens_per_second=args.batch * steps / (perf["median_ms"] / 1000),
                             **perf))
    return rows


def checkpoint_metrics(args, device):
    from torch.utils.data import DataLoader

    rows = []
    for path in args.checkpoints:
        model, state = load_model(path, torch.device("cpu"))
        model.eval()
        methods = [Path(path).stem]
        configs = {}
        if args.scenario == "quant":
            from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig, quantize_

            model.to(DTYPES[args.precision])
            configs = {"int8": Int8WeightOnlyConfig, "int4": Int4WeightOnlyConfig}
            methods.extend(args.quant_formats)
        task = "classifier" if model.cfg.labels else "lm"
        if args.data is None:
            raise ValueError("--data is required to evaluate held-out quality")
        works, _ = load_works(args.data)
        batches = DataLoader(TextChunks(works, "test", state["vocab"], state["labels"],
                                        model.cfg.context, task), batch_size=args.batch, collate_fn=collate)
        ids = next(iter(batches))[0].to(device)
        for method in methods:
            variant = copy.deepcopy(model).to(device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            try:
                if method in configs:
                    quantize_(variant, configs[method]())
                with tempfile.TemporaryDirectory() as temp:
                    target = Path(temp) / "weights.pt"
                    torch.save(variant.state_dict(), target)
                    size = target.stat().st_size
                run = torch.compile(variant) if args.with_compile else variant
                with torch.inference_mode():
                    perf = record(args, device, lambda: run(ids))
                quality = evaluate(variant, batches, device, model.cfg.labels)
                rows.append(dict(method=method, status="ok", batch=ids.size(0), length=ids.size(1),
                                 bytes=size, parameters=sum(p.numel() for p in variant.parameters()),
                                 **perf, **quality))
                del run
            except torch.OutOfMemoryError as error:
                rows.append(dict(method=method, status="oom", reason=str(error)))
            finally:
                del variant
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["gpu", "profile", "overhead", "amp", "compile",
                                            "memory", "attention", "transformer", "distill",
                                            "quant", "inference", "summary"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=DTYPES, default="fp16")
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--batch-sizes", type=int, nargs="+")
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--generation-steps", type=int, nargs="+", default=[8, 32, 64])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--validate-length", type=int, default=256)
    parser.add_argument("--checkpoints", nargs="+")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--quant-formats", nargs="+", choices=["int8", "int4"], default=["int8"])
    parser.add_argument("--compile-backend")
    parser.add_argument("--prompt")
    for flag in ("tiny", "profile", "vary-shapes", "with-compile", "memory-snapshot"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    scenario = args.scenario
    args.lengths = args.lengths or ([128, 256, 512, 1024, 2048, 4096]
                                  if scenario == "attention" else [128])
    args.batch_sizes = args.batch_sizes or [args.batch]
    if min(args.batch, args.microbatch, *args.lengths, *args.batch_sizes, *args.generation_steps) < 1:
        parser.error("batch and lengths must be positive")
    if scenario in {"inference", "distill", "quant"} and not args.checkpoints:
        parser.error("--checkpoints is required")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu for smoke tests.")
    Path(args.output).parent.mkdir(exist_ok=True, parents=True)
    design = {
        "gpu": ["eager"], "profile": ["eager"], "amp": ["fp32", "fp16", "bf16"] +
        (["tf32"] if device.type == "cuda" else []),
        "compile": ["eager", "compiled", "dynamic"], "memory": ["eager", "accumulate", "checkpoint"],
        "transformer": ["naive", "eager", "combined"], "summary": ["naive", "eager", "combined"],
    }
    args.profile |= scenario == "profile"
    if scenario == "attention":
        methods = args.methods or ["naive", "math", "flash", "efficient", "auto", "compiled"]
        rows = [row for method, length in product(methods, args.lengths)
                for row in attention_case(args, device, method, length)]
    elif scenario == "overhead":
        rows = overhead(args, device)
    elif scenario == "inference":
        rows = inference(args, device)
    elif scenario in {"quant", "distill"}:
        rows = checkpoint_metrics(args, device)
    else:
        rows = [shape_case(args, device, method, length, batch, scenario)
                for method, length, batch in product(args.methods or design[scenario],
                                                     args.lengths, args.batch_sizes)]
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_results(args.output, device, rows, settings)


if __name__ == "__main__":
    main()
