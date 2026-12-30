"""13.2J. Dependency groups, duplicate screening and local review outputs."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def group_rows(rows: list[dict]) -> list[dict]:
    """Transitive closure of source, exact copy and probable sequence links."""
    parents = list(range(len(rows)))
    first = {}
    buckets = defaultdict(list)
    pairs = []

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, row in enumerate(rows):
        if i != row["id"]:
            raise ValueError("Expected contiguous record IDs")
        ident = (row.get("sha256"), row.get("frame"))
        for key, value in (("family", row["family"]), ("sequence", row.get("sequence")),
                           ("exact", ident if ident[0] else None)):
            if not value:
                continue
            j = first.setdefault((key, value), i)
            if j == i:
                continue
            parents[find(i)] = find(j)
            if key == "exact":
                row["duplicate_of"] = j
                row["flags"].append("exact_copy")
                if rows[j].get("mask_sha256") != row.get("mask_sha256"):
                    for r in (rows[j], row):
                        r["flags"].append("label_conflict")
        if "_gray" not in row or "duplicate_of" in row:
            continue
        # At most three changed bits leaves at least one equal 16-bit band.
        bits = int(row["dhash"], 16)
        candidates = set()
        for band in range(4):
            bucket = buckets[band, (bits >> (16*band)) & 65535]
            candidates.update(bucket)
            bucket.append(i)
        for j in sorted(candidates):
            other = rows[j]
            if row["family"] == other["family"]:
                continue
            distance = (bits ^ int(other["dhash"], 16)).bit_count()
            if distance <= 3:
                mae = float(np.mean(cv2.absdiff(row["_gray"], other["_gray"])))
                if mae <= 5:
                    pairs.append(dict(a=j, b=i, changed_bits=distance, gray_mae=mae,
                                      cross_split=row["split"] != other["split"]))
                    row["flags"].append("similar")
                    other["flags"].append("similar")
                    parents[find(i)] = find(j)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        row.pop("_gray", None)
        groups[find(i)].append(row)
    for group in groups.values():
        splits = sorted({r["split"] for r in group})
        for row in group:
            row.update(group=group[0]["id"], group_size=len(group), group_splits=splits)
            if len(splits) > 1:
                row["flags"].append("split_overlap")
            row["flags"] = sorted(set(row["flags"]))
    return pairs


def save_csv(path, records, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            values = {}
            for key in columns:
                value = r.get(key)
                if isinstance(value, (list, dict)):
                    value = json.dumps(value, ensure_ascii=False)
                if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
                    value = "'"+value
                values[key] = value
            writer.writerow(values)


def finish(out: Path, rows: list, registry: dict):
    pairs = group_rows(rows)
    summary = {}
    for dataset in registry["sources"]:
        records = [r for r in rows if r["dataset"] == dataset]
        summary[dataset] = dict(records=len(records), status=Counter(r["status"] for r in records),
            flags=Counter(f for r in records for f in r["flags"]),
            masks=sum("classes" in r for r in records), families=len({r["family"] for r in records}),
            scales=Counter(r["scale"] for r in records if "scale" in r),
            selections=Counter(r["selection"] for r in records if r.get("selection")))
    registry.update(summary=summary, rows=len(rows), pairs=len(pairs),
                    groups=len({r["group"] for r in rows}),
                    split_overlap_groups=len({r["group"] for r in rows if "split_overlap" in r["flags"]}))
    columns = list(dict.fromkeys(k for row in rows for k in row))
    save_csv(out/"inventory.csv", rows, columns)
    save_csv(out/"issues.csv", [r for r in rows if r["flags"] or r["status"] == "invalid"], columns)
    save_csv(out/"similar.csv", pairs, ["a", "b", "changed_bits", "gray_mae", "cross_split"])
    with (out/"samples.jsonl").open("w", encoding="utf-8") as stream:
        for r in rows:
            stream.write(json.dumps(r, allow_nan=False)+"\n")
    fields = ("id", "dataset", "source", "split", "status", "preview", "flags", "group",
              "selection", "frame", "target_pct", "red_pct", "scale", "edge_shape", "error")
    payload = [{k: r[k] for k in fields if k in r} for r in rows]
    template = Path(__file__).with_name("dataset_review.html").read_text(encoding="utf-8")
    data = json.dumps(payload).replace("<", "\\u003c")
    (out/"index.html").write_text(template.replace("__ROWS__", data), encoding="utf-8")
    (out/"registry.json").write_text(json.dumps(registry, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v["status"] for k, v in summary.items()}), flush=True)
