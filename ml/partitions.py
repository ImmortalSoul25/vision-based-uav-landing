"""13.2L. Reproducible, family-disjoint K.10 benchmark and J intake ledger."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from real_video.dataset import digest
from real_video.dataset_review import save_csv
from real_video.verify_dataset import verify as verify_intake
from simulation.synthetic_sequences import verify_sequences
from simulation.synthetic_world import LAYOUTS, NEGATIVES, WEATHER

SPLITS = ("train", "validation", "test")
INPUTS = ("registry.json", "samples.jsonl")
ARTIFACTS = ("balance.csv", "review.csv", "families.csv", "priority.csv", "priority.jpg")
DEFAULT_J = Path("results/ml/intake_j_roads")
DEFAULT_K = Path("results/ml/k10")


def read_rows(folder: Path) -> list[dict]:
    return [json.loads(line) for line in (folder/"samples.jsonl").read_bytes().splitlines()]


def fingerprint(folder: Path) -> dict:
    return {name: digest(folder/name) for name in INPUTS}


def assign(rows: list[dict], seed: int) -> dict:
    """Hold out one quarter of each layout/weather cell. Rotate the evaluation role."""
    cells = defaultdict(set)
    identities = {}
    for r in rows:
        family = r["family"]
        world = r["world"]
        cell = r["dataset"], world["weather"]
        if (world["layout"] != cell[0] or r["sequence"] != family
                or identities.setdefault(family, world) != world):
            raise ValueError("Inconsistent scene identity")
        cells[cell].add(family)
    expected = {(k, w) for k in LAYOUTS for w in WEATHER}
    sizes = {len(v) for v in cells.values()}
    if set(cells) != expected or len(sizes) != 1 or next(iter(sizes)) % 4:
        raise ValueError("Need balanced K.10 batches with a multiple of 128 sequences")
    result = {}
    for (kind, weather), families in sorted(cells.items()):
        order = sorted(families, key=lambda f: sha256(f"{seed}/{f}".encode()).digest())
        for i, family in enumerate(order):
            parity = (LAYOUTS.index(kind)+WEATHER.index(weather)+i) % 2
            result[family] = SPLITS[1+parity] if i < len(order)//4 else "train"
    return rebalance(rows, cells, result)


def rebalance(rows: list[dict], cells: dict, assignment: dict) -> dict:
    """Greedily reduce metadata imbalance, preserving all cell and family quotas."""
    hist = defaultdict(Counter)
    for row in sorted(rows, key=lambda r: (r["family"], r["frame"])):
        counts = hist[row["family"]]
        counts["material/"+row["world"]["material"]] += 1
        counts["size/"+row["scale"]] += 1
        counts["occluded"] += int("occluded" in row["flags"])
        counts["cropped"] += int(row.get("touches_border", False))
        counts["target_area"] += row["pixels"]["1"]/(row["width"]*row["height"])
    keys = sorted({k for c in hist.values() for k in c})
    vectors = {f: np.array([hist[f][k] for k in keys]) for f in sorted(hist)}
    expected = np.outer([.75, .125, .125], sum(vectors.values()))
    actual = np.array([sum(v for f, v in vectors.items() if assignment[f] == split)
                       for split in SPLITS])
    pairs = [pair for cell in sorted(cells) for pair in combinations(sorted(cells[cell]), 2)]
    for _ in range(len(hist)):
        residual = actual-expected
        best, swap = -1e-10, None
        for a, b in pairs:
            i, j = SPLITS.index(assignment[a]), SPLITS.index(assignment[b])
            if i == j:
                continue
            delta = vectors[b]-vectors[a]
            change = (((2*residual[i]+delta)*delta)/np.maximum(1, expected[i])
                      + ((delta-2*residual[j])*delta)/np.maximum(1, expected[j])).sum()
            if change < best:
                best, swap = change, (a, b, i, j, delta)
        if swap is None:
            break
        a, b, i, j, delta = swap
        assignment[a], assignment[b] = assignment[b], assignment[a]
        actual[i] += delta
        actual[j] -= delta
    return assignment


def check_leakage(rows: list[dict], assignment: dict) -> None:
    """Fail closed if a frozen assignment would split a dependency."""
    owners = {}
    images = set()
    for r in rows:
        split = assignment[r["family"]]
        if split not in SPLITS or r["sha256"] in images:
            raise ValueError("Invalid split or repeated source image")
        images.add(r["sha256"])
        for field in ("family", "sequence", "group", "site", "flight", "sha256"):
            value = r.get(field)
            if value is not None and owners.setdefault((field, value), split) != split:
                raise ValueError(f"Cross-split {field} dependency")
        site = ("world_seed", r["world"]["seed"])
        if owners.setdefault(site, split) != split:
            raise ValueError("Cross-split renderer seed")


def disposition(r: dict, linked: set) -> str:
    """Every J row receives a documented disposition, never a guessed class."""
    if r["status"] in ("missing", "invalid", "quarantined", "draft"):
        return r["status"]
    if r["dataset"] in ("images", "videos"):
        return "development_media"
    if r["dataset"].startswith("roads_"):
        return "road_review" if r["status"] != "reviewed" else "road_site_and_rights"
    if r["status"] == "unlabeled":
        return "unlabeled"
    if "label_conflict" in r["flags"] or "multiple_instances" in r["flags"]:
        return "ambiguous_annotation"
    if "airport_runways_03" in linked:
        return "unresolved_provenance_group"
    if r["dataset"] == "athletic_tracks_01" and not r.get("selection"):
        return "track_geometry_review"
    if "classes" in r and not any(r["pixels"][k] for k in ("0", "2", "3")):
        return "positive_only"
    return "pending_independent_review"


def ledger(real: list[dict]) -> list[dict]:
    linked = defaultdict(set)
    for r in real:
        linked[r["group"]].add(r["dataset"])
    result = []
    for r in real:
        sources = linked[r["group"]]
        result.append(dict(id=r["id"], dataset=r["dataset"], source=r["source"],
                           frame=r.get("frame"), group=r["group"], family=r["family"],
                           source_split=r["split"], linked=sorted(sources), status=r["status"],
                           reason=disposition(r, sources), flags=r["flags"],
                           mask=r.get("classes"), preview=r.get("preview"), eligible=False,
                           sha256=r.get("sha256"), mask_sha256=r.get("mask_sha256"),
                           geometry=r.get("edge_shape"), area=r.get("target_pct")))
    return result


def priority(excluded: list[dict]) -> list[dict]:
    """One possible re-annotation per group, never an automatic approval."""
    selected = {}
    for row in sorted(excluded, key=lambda r: (
            r["geometry"] != "straight_candidate", -(r["area"] or 0), r["id"])):
        if (row["reason"] == "positive_only" and row["dataset"] in
                ("airport_runways_01", "athletic_tracks_01") and row["preview"]):
            selected.setdefault(row["group"], row)
    return sorted(selected.values(), key=lambda r: r["id"])


def contact_sheet(real: Path, picks: list[dict], output: Path):
    """Keep the complete source/overlay pair visible at its native preview aspect."""
    tiles = []
    for row in picks:
        tile = np.zeros((180, 360, 3), np.uint8)
        im = cv2.imread(str(real/row["preview"]))
        h, w = im.shape[:2]
        scale = min(360/w, 154/h)
        im = cv2.resize(im, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
        tile[25:25+len(im), :im.shape[1]] = im
        cv2.putText(tile, f"#{row['id']}   {row['dataset']}   group {row['group']}",
                    (5, 17), 0, .45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    while not tiles or len(tiles) % 3:
        tiles.append(np.zeros((180, 360, 3), np.uint8))
    if not cv2.imwrite(str(output), np.vstack([np.hstack(tiles[i:i+3])
                                              for i in range(0, len(tiles), 3)])):
        raise OSError("Cannot write priority preview")


def stats(rows: list[dict]) -> dict:
    counts = Counter()
    for r in rows:
        counts.update(r["pixels"])
    supervised = sum(counts.values())-counts["255"]
    if not supervised or not counts["1"] or counts["1"] == supervised:
        raise ValueError("Missing supervision or class diversity")
    return dict(images=len(rows), families=len({r["family"] for r in rows}),
                layouts=Counter(r["dataset"] for r in rows),
                weather=Counter(r["weather"] for r in rows),
                materials=Counter(r["material"] for r in rows),
                scales=Counter(r["scale"] for r in rows), pixels=counts,
                target_pct_known=round(100*counts["1"]/supervised, 4),
                ignored_pct=round(100*counts["255"]/sum(counts.values()), 4),
                occluded=sum("occluded" in r["flags"] for r in rows),
                touches_border=sum(r["touches_border"] for r in rows))


def plan(rows: list[dict], seed: int) -> dict:
    assignment = assign(rows, seed)
    check_leakage(rows, assignment)
    parts = {s: [] for s in SPLITS}
    for r in rows:
        split = assignment[r["family"]]
        if (r["status"] != "imported" or "synthetic" not in r["flags"]
                or r["pixels"]["3"] or "label_conflict" in r["flags"]
                or (r["dataset"] in NEGATIVES and (r["pixels"]["1"] or not r["pixels"]["2"]))
                or (not r["pixels"]["1"] and "target_out_of_view" not in r["flags"]
                    and r["dataset"] not in NEGATIVES)):
            raise ValueError(f"Unexpected synthetic supervision at {r['id']}")
        entry = {key: r[key] for key in ("id", "dataset", "family", "sequence", "group",
                 "frame", "time_s", "source", "sha256", "classes", "mask_sha256", "binary",
                 "width", "height", "scale", "pixels", "flags")}
        entry.update(split=split, training_ready=split == "train", domain="synthetic",
                     touches_border=r.get("touches_border", False),
                     weather=r["world"]["weather"], material=r["world"]["material"])
        parts[split].append(entry)
    return parts


def lines(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, allow_nan=False)+"\n" for r in rows).encode()


def inventory(real: Path, synthetic: Path, seed: int):
    real_rows, generated = read_rows(real), read_rows(synthetic)
    excluded = ledger(real_rows)
    if not excluded:
        raise ValueError("Empty J snapshot")
    if {r.get("sha256") for r in real_rows} & {r["sha256"] for r in generated}:
        raise ValueError("Image appears in both source domains")
    parts = plan(generated, seed)
    report = dict(version=1, seed=seed, ignore_index=255, synthetic=fingerprint(synthetic),
                  real=fingerprint(real), counts={k: stats(v) for k, v in parts.items()},
                  excluded=Counter(r["reason"] for r in excluded),
                  review_priority=Counter(r["dataset"] for r in priority(excluded)),
                  real_records=len(excluded), real_test_available=False,
                  mixed_real_groups=len({r["group"] for r in excluded if len(r["linked"])>1}),
                  manifests={k: sha256(lines(v)).hexdigest() for k, v in parts.items()})
    return parts, excluded, report


def validate_inputs(real: Path, synthetic: Path):
    verify_sequences(synthetic)
    verify_intake(real)


def verify(output: Path, real: Path, synthetic: Path, seed: int, *, inputs=True):
    """Recompute release and compare all bytes, even if a manifest was reordered."""
    if inputs:
        validate_inputs(real, synthetic)
    parts, excluded, report = inventory(real, synthetic, seed)
    for key, rows in {**parts, "excluded": excluded}.items():
        if (output/f"{key}.jsonl").read_bytes() != lines(rows):
            raise ValueError(f"Altered {key} manifest")
    for filename in ARTIFACTS:
        report[filename] = digest(output/filename)
    if json.loads((output/"report.json").read_bytes()) != report:
        raise ValueError("Snapshot, policy or report changed")
    return report


def build(output: Path, real: Path, synthetic: Path, seed: int):
    if output.exists():
        raise FileExistsError(output)
    validate_inputs(real, synthetic)
    parts, excluded, report = inventory(real, synthetic, seed)
    output.mkdir(parents=True)
    for key, rows in {**parts, "excluded": excluded}.items():
        (output/f"{key}.jsonl").write_bytes(lines(rows))
    family_rows = [r for rows in parts.values() for r in rows if r["frame"] == 0]
    save_csv(output/"families.csv", family_rows, ["family", "group", "split", "dataset",
                                                "weather", "material"])
    save_csv(output/"review.csv", excluded, list(excluded[0]))
    picks = priority(excluded)
    save_csv(output/"priority.csv", picks, list(excluded[0]))
    contact_sheet(real, picks, output/"priority.jpg")
    balance = [dict(split=k, **v) for k, v in report["counts"].items()]
    save_csv(output/"balance.csv", balance, list(balance[0]))
    for filename in ARTIFACTS:
        report[filename] = digest(output/filename)
    (output/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return verify(output, real, synthetic, seed, inputs=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real", type=Path, default=DEFAULT_J)
    parser.add_argument("--synthetic", type=Path, default=DEFAULT_K)
    parser.add_argument("--seed", type=int, default=13212)
    parser.add_argument("--verify", action="store_true")
    args = vars(parser.parse_args())
    cv2.setNumThreads(1)
    result = (verify if args.pop("verify") else build)(**args)
    print({k: v["images"] for k, v in result["counts"].items()})
    print(result["excluded"])
