"""Train or distill a Japanese Transformer, with held-out evaluation."""

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import TextChunks, collate, load_works, vocabulary
from .measurement import synchronize, write_results
from .model import Config, Transformer


def objective(logits, targets):
    if targets.ndim == 1:
        return F.cross_entropy(logits, targets, reduction="sum")
    return F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=0, reduction="sum")


def distillation_loss(student, teacher, targets, temperature, alpha):
    soft = F.kl_div(
        F.log_softmax(student.float() / temperature, dim=-1),
        F.softmax(teacher.float() / temperature, dim=-1), reduction="sum",
    )
    return (1 - alpha) * objective(student, targets) + alpha * temperature**2 * soft


@torch.inference_mode()
def evaluate(model, batches, device, labels):
    model.eval()
    total_loss, count = 0.0, 0
    confusion = torch.zeros(labels, labels, dtype=torch.long)
    for ids, targets in batches:
        ids, targets = ids.to(device), targets.to(device)
        logits = model(ids).float()
        total_loss += objective(logits, targets).item()
        if labels:
            count += targets.numel()
            pairs = targets * labels + logits.argmax(dim=-1)
            confusion += torch.bincount(pairs.cpu(), minlength=labels**2).reshape(labels, labels)
        else:
            count += targets.count_nonzero().item()
    loss = total_loss / count
    if labels:
        correct = confusion.diag()
        f1 = (2 * correct / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)).mean()
        return dict(loss=loss, accuracy=float(correct.sum() / count), macro_f1=float(f1))
    return dict(loss=loss, perplexity=math.exp(loss) if loss < 700 else float("inf"))


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Transformer(Config(**state["config"]))
    model.load_state_dict(state["model"])
    return model.to(device), state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--task", choices=["classifier", "lm"], default="classifier")
    parser.add_argument("--student", action="store_true")
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch, args.accumulate, args.context) < 1:
        parser.error("epochs, batch, accumulation and context must be positive")
    if args.teacher and (not args.student or args.task != "classifier"):
        parser.error("distillation requires --student and classification")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rows, labels = load_works(args.data)
    vocab = vocabulary(rows)
    size = (48, 3, 2) if args.tiny else (192, 3, 2) if args.student else (384, 6, 6)
    config = Config(len(vocab) + 2, len(labels) if args.task == "classifier" else 0,
                    *size, args.context, checkpointing=args.checkpointing)
    model = Transformer(config).to(device)
    teacher = None
    if args.teacher:
        teacher, state = load_model(args.teacher, device)
        if state["labels"] != labels or state["vocab"] != vocab or teacher.cfg.context < args.context:
            parser.error("teacher requires matching vocabulary, labels and sufficient context")
        teacher.eval().requires_grad_(False)

    batches = {
        split: DataLoader(TextChunks(rows, split, vocab, labels, args.context, args.task),
                          batch_size=args.batch, shuffle=split == "train", collate_fn=collate,
                          generator=torch.Generator().manual_seed(args.seed),
                          pin_memory=device.type == "cuda", num_workers=args.workers)
        for split in ("train", "valid", "test")
    }
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.precision)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    training = torch.compile(model) if args.compile else model
    history = []
    for epoch in range(args.epochs):
        training.train()
        synchronize(device)
        start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        total_tokens, denominator = 0, 0
        for i, (ids, targets) in enumerate(batches["train"], 1):
            total_tokens += ids.count_nonzero().item()
            denominator += targets.count_nonzero().item() if args.task == "lm" else targets.numel()
            ids, targets = ids.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits = training(ids)
                if teacher is None:
                    loss = objective(logits, targets)
                else:
                    with torch.no_grad():
                        teacher_logits = teacher(ids)
                    loss = distillation_loss(logits, teacher_logits, targets, 2.0, 0.5)
            scaler.scale(loss).backward()
            if i % args.accumulate == 0 or i == len(batches["train"]):
                scaler.unscale_(optimizer)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(denominator)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                denominator = 0
        synchronize(device)
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        history.append(dict(epoch=epoch + 1, split="valid", tokens_per_second=total_tokens / seconds,
                            train_seconds=seconds, allocated_mib=peak,
                            **evaluate(model, batches["valid"], device, config.labels)))
        print(history[-1], flush=True)
    history.append(dict(split="test", **evaluate(model, batches["test"], device, config.labels)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=asdict(config), vocab=vocab, labels=labels, model=model.state_dict()),
               args.output)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_results(args.output, device, history, settings)


if __name__ == "__main__":
    main()
