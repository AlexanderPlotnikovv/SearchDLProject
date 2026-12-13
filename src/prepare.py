"""Validate the BEIR Quora files and assign zero-based corpus row IDs."""

import argparse
import csv
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/quora.zip"


def download(root: Path) -> None:
    """Download Quora once and extract only the four files needed for search."""
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "quora.zip"
    if not archive.exists():
        temp = archive.with_suffix(".part")
        urlretrieve(URL, temp)
        temp.replace(archive)
    with ZipFile(archive) as source:
        for name in ("corpus.jsonl", "queries.jsonl", "qrels/dev.tsv", "qrels/test.tsv"):
            source.extract(f"quora/{name}", root)


def questions(path: Path) -> Iterator[tuple[str, str]]:
    """Yield unique original IDs and nonempty question texts in file order."""
    seen: set[str] = set()
    with path.open(encoding="utf-8") as file:
        for line, record in enumerate(file, start=1):
            item = json.loads(record)
            key, text = item["_id"], item["text"]
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"{path}:{line}: missing or duplicate ID")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line}: empty question")
            seen.add(key)
            yield key, text
    if not seen:
        raise ValueError(f"{path}: empty file")


def validate(data: Path, docs: set[str]) -> dict[str, int]:
    """Check split membership and count queries with retrievable positives."""
    queries = {key for key, _ in questions(data / "queries.jsonl")}
    stats = dict(documents=len(docs), queries=len(queries), overlap=len(docs & queries))
    covered: set[str] = set()
    for split in ("dev", "test"):
        positives: set[str] = set()
        with (data / "qrels" / f"{split}.tsv").open(encoding="utf-8") as file:
            for row in csv.DictReader(file, delimiter="\t"):
                query, doc = row["query-id"], row["corpus-id"]
                if query not in queries or doc not in docs:
                    raise ValueError(f"Unknown ID in {split}: {query}, {doc}")
                if query != doc and float(row["score"]) > 0:
                    positives.add(query)
        if not positives or covered & positives:
            raise ValueError(f"Empty or overlapping {split} split")
        stats[split] = len(positives)
        covered.update(positives)
    if queries != covered:
        raise ValueError(f"{len(queries - covered)} queries lack a non-self positive")
    return stats


def prepare(data: Path, output: Path) -> dict[str, int]:
    """Write the SQLite corpus and a pickle-free array of original IDs.

    Args:
        data: Extracted BEIR directory containing JSONL files and qrels.
        output: Destination directory for corpus.sqlite and doc_ids.npy.

    Returns:
        Counts of documents, queries, overlapping IDs and queries per split.
    """
    output.mkdir(parents=True, exist_ok=True)
    ids: list[str] = []
    with TemporaryDirectory(dir=output) as temp:
        db = Path(temp) / "corpus.sqlite"
        with closing(sqlite3.connect(db)) as conn:
            conn.execute(
                "CREATE TABLE questions (row_id INTEGER PRIMARY KEY, "
                "doc_id TEXT UNIQUE NOT NULL, text TEXT NOT NULL)"
            )
            for i, (key, text) in enumerate(questions(data / "corpus.jsonl")):
                conn.execute("INSERT INTO questions VALUES (?, ?, ?)", (i, key, text))
                ids.append(key)
            conn.commit()
        stats = validate(data, set(ids))
        mapping = Path(temp) / "doc_ids.npy"
        np.save(mapping, np.asarray(ids))
        db.replace(output / db.name)
        mapping.replace(output / mapping.name)
    return stats


def main() -> None:
    """Prepare a local dataset, optionally downloading it first."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data/quora"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if args.download:
        if args.data.name != "quora":
            parser.error("--download requires a data directory named quora")
        download(args.data.parent)
    print(prepare(args.data, args.output))


if __name__ == "__main__":
    main()
