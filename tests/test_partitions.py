"""13.2L. No external media or ML runtime required."""
from collections import Counter
import json

import pytest

from ml import partitions as p


def fixture():
    rows = []
    for kind in p.LAYOUTS:
        for weather in p.WEATHER:
            for _ in range(4):
                group = len(rows)//2
                name = f"site-{group}"
                for frame in (0, 1):
                    id_ = len(rows)
                    positive = int(kind not in p.NEGATIVES)
                    rows.append(dict(id=id_, dataset=kind, frame=frame, time_s=frame*6,
                        world=dict(weather=weather, material="concrete", layout=kind, seed=group),
                        family=name, sequence=name, group=group, flags=["synthetic"],
                        status="imported", sha256=str(id_), mask_sha256="mask",
                        width=3, height=1, scale="small" if positive else "none",
                        pixels={"0": 1, "1": positive, "2": 1-positive, "3": 0, "255": 1},
                        source="image", classes="classes", binary="binary"))
    return rows


def test_balanced_replay():
    rows = fixture()
    assert p.assign(rows, 5) == p.assign(rows[::-1], 5)
    assert p.assign(rows, 5) != p.assign(rows, 6)
    parts = p.plan(rows, 5)
    assert [len(parts[k]) for k in p.SPLITS] == [192, 32, 32]
    seen = set()
    for split, entries in parts.items():
        assert all(r["training_ready"] == (split == "train") for r in entries)
        assert len(set(Counter(r["dataset"] for r in entries).values())) == 1
        assert len(set(Counter(r["weather"] for r in entries).values())) == 1
        families = {r["family"] for r in entries}
        assert not seen.intersection(families)
        seen.update(families)
        assert p.stats(entries)["ignored_pct"] == 33.3333


@pytest.mark.parametrize("field", ["site", "flight", "group", "sequence", "sha256", "world_seed"])
def test_forbidden_links(field):
    rows = fixture()
    assignment = p.assign(rows, 3)
    a, b = [next(r for r in rows if assignment[r["family"]] == name)
            for name in ("train", "test")]
    if field == "world_seed":
        b["world"]["seed"] = a["world"]["seed"]
    else:
        a[field] = b[field] = "shared"
    with pytest.raises(ValueError):
        p.check_leakage(rows, assignment)


def test_incomplete_and_conflicted():
    rows = fixture()
    with pytest.raises(ValueError):
        p.assign(rows[:-2], 0)
    rows[1]["world"]["seed"] = -1
    with pytest.raises(ValueError):
        p.assign(rows, 0)
    rows = fixture()
    rows[0]["flags"].append("label_conflict")
    with pytest.raises(ValueError):
        p.plan(rows, 0)


def test_rebalance_keeps_quotas_and_moves_complete_families():
    rows = fixture()
    initial = {r["family"]: "train" for r in rows}
    cells = {}
    for r in rows:
        group = r["group"]
        key = (r["dataset"], r["world"]["weather"])
        cells.setdefault(key, set()).add(r["family"])
        if group % 4 == 0:
            initial[r["family"]] = "test" if group % 8 == 0 else "validation"
        r["world"]["material"] = "asphalt" if group % 4 < 2 else "concrete"
    result = p.rebalance(rows, cells, initial.copy())
    for families in cells.values():
        assert Counter(initial[f] for f in families) == Counter(result[f] for f in families)
    for split in ("test", "validation"):
        assert {r["world"]["material"] for r in rows if result[r["family"]] == split} == {
            "asphalt", "concrete"}


def test_real_groups_and_candidates():
    def real(i, kind, group):
        return dict(fixture()[0], id=i, dataset=kind, group=group, split="train",
                    pixels={"0": 0, "1": 1, "2": 0, "3": 0, "255": 2},
                    selection="shortlist", preview="preview.jpg")
    rows = [real(0, "airport_runways_01", 0), real(1, "airport_runways_03", 0),
            real(2, "athletic_tracks_01", 2), real(3, "athletic_tracks_01", 2),
            real(4, "roads_02", 4), real(5, "videos", 5)]
    rows[3]["edge_shape"] = "straight_candidate"
    result = p.ledger(rows)
    assert result[0]["reason"] == "unresolved_provenance_group"
    assert [r["id"] for r in p.priority(result)] == [3]
    assert not any(r["eligible"] for r in result)
    assert result[4]["reason"] == "road_review"
    assert result[5]["reason"] == "development_media"


def test_frozen_files(tmp_path, monkeypatch):
    # Artifact validators have dedicated tests. Isolate the partition file format here.
    monkeypatch.setattr(p, "validate_inputs", lambda *args: None)
    real, syn, out = [tmp_path/name for name in ("real", "syn", "out")]
    for folder in (real, syn):
        folder.mkdir()
        (folder/"registry.json").write_text("{}")
    (syn/"samples.jsonl").write_bytes(p.lines(fixture()))
    (real/"samples.jsonl").write_bytes(p.lines([dict(fixture()[0], dataset="videos",
                                                    split="local", sha256="video")]))
    report = p.build(out, real, syn, 8)
    assert p.verify(out, real, syn, 8) == report
    with pytest.raises(FileExistsError):
        p.build(out, real, syn, 8)
    with pytest.raises(ValueError):
        p.verify(out, real, syn, 9)
    (out/"test.jsonl").write_bytes((out/"train.jsonl").read_bytes())
    with pytest.raises(ValueError, match="Altered test"):
        p.verify(out, real, syn, 8)
