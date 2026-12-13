"""Download Aozora metadata and a deterministic subset of eligible works."""

import argparse
import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

INDEX = "https://www.aozora.gr.jp/index_pages/list_person_all_extended_utf8.zip"
AUTHORS = ("000035", "000081", "000148", "000879")
MINIMUM = 512


def fetch(url):
    parts = urlsplit(url)
    if parts.hostname not in {"www.aozora.gr.jp", "aozora.gr.jp"}:
        raise ValueError(f"Unexpected host: {url}")
    safe_url = parts._replace(scheme="https").geturl()
    with urllib.request.urlopen(safe_url, timeout=30) as response:
        return response.read()


def unzip(raw, suffix):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        name, = [name for name in archive.namelist() if name.endswith(suffix)]
        return archive.read(name)


def clean(raw, encoding):
    pages = raw.decode(encoding).replace("\r\n", "\n").split("\n")
    rules = [i for i, line in enumerate(pages) if re.fullmatch(r"-{10,}", line)]
    if len(rules) >= 2:
        pages = pages[rules[1] + 1:]
    end = next((i for i, line in enumerate(pages) if line.startswith("底本：")), len(pages))
    text = "\n".join(pages[:end])
    text = re.sub(r"《[^》]*》|［＃[^］]*］|｜", "", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/aozora.jsonl"))
    parser.add_argument("--per-author", type=int, default=12)
    args = parser.parse_args()
    if args.per_author < 6:
        parser.error("--per-author needs at least 6 works per author")
    index_raw = fetch(INDEX)
    rows = list(csv.DictReader(io.StringIO(unzip(index_raw, ".csv").decode("utf-8-sig"))))
    works, used_ids = [], set()
    for author in AUTHORS:
        candidates = [
            row for row in rows if row["人物ID"].zfill(6) == author
            and row["役割フラグ"] == "著者" and row["作品著作権フラグ"] == "なし"
            and row.get("文字遣い種別") == "新字新仮名"
            and row.get("テキストファイルURL", "").endswith(".zip")
        ]
        candidates.sort(key=lambda row: (
            hashlib.sha256(f'{author}:{row["作品ID"]}'.encode()).hexdigest()
        ))
        selected, titles = [], set()
        for row in candidates:
            work_id, title = row["作品ID"], row["作品名"]
            if work_id in used_ids or title in titles:
                continue
            url = row["テキストファイルURL"]
            raw = fetch(url)
            content = clean(unzip(raw, ".txt"), "cp932")
            if len(content) < MINIMUM:
                continue
            index = len(selected)
            split = "test" if index % 6 == 0 else "valid" if index % 6 == 1 else "train"
            selected.append(dict(id=work_id, title=title, author=author, text=content,
                                 split=split, source=url, card=row["図書カードURL"],
                                 sha256=hashlib.sha256(raw).hexdigest()))
            used_ids.add(work_id)
            titles.add(title)
            if len(selected) == args.per_author:
                break
        if len(selected) != args.per_author:
            raise RuntimeError(f"Not enough eligible works by {author}")
        works.extend(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(w, ensure_ascii=False) + "\n" for w in works),
                           encoding="utf-8")
    manifest = [{k: v for k, v in w.items() if k != "text"} for w in works]
    args.output.with_suffix(".manifest.json").write_text(json.dumps(
        {"index": INDEX, "index_sha256": hashlib.sha256(index_raw).hexdigest(), "works": manifest},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
