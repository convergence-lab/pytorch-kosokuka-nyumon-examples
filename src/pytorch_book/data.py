import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


def load_works(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Work IDs must be unique across splits")
    if {row["split"] for row in rows} != {"train", "valid", "test"}:
        raise ValueError("Expected train, valid and test work splits")
    labels = sorted({row["author"] for row in rows if row["split"] == "train"})
    if any(row["author"] not in labels for row in rows):
        raise ValueError("Evaluation has unknown authors")
    return rows, labels


def vocabulary(rows, limit=4094):
    counts = Counter(char for row in rows if row["split"] == "train" for char in row["text"])
    chars = sorted(counts, key=lambda char: (-counts[char], char))[:limit]
    return {char: i for i, char in enumerate(chars, start=2)}


class TextChunks(Dataset):
    def __init__(self, rows, split, vocab, labels, context, task, max_per_work=64):
        self.samples = []
        window = context + (task == "lm")
        stride = context
        for work in rows:
            if work["split"] != split:
                continue
            text = work["text"]
            for offset in range(0, min(len(text), stride * max_per_work), stride):
                chunk = text[offset:offset + window]
                if len(chunk) < min(window, 16):
                    continue
                ids = torch.tensor([vocab.get(char, 1) for char in chunk], dtype=torch.long)
                pair = (ids[:-1], ids[1:]) if task == "lm" else (ids, labels.index(work["author"]))
                self.samples.append(pair)
        if not self.samples:
            raise ValueError(f"No {split} chunks")

    def __getitem__(self, index):
        return self.samples[index]

    def __len__(self):
        return len(self.samples)


def collate(samples):
    x, y = zip(*samples)
    labels = pad_sequence(y, batch_first=True) if isinstance(y[0], torch.Tensor) else torch.tensor(y)
    return pad_sequence(x, batch_first=True), labels
