"""Build and review offline road segment suggestions without auto-labelling."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from real_video.annotate_masks import Editor, HEIGHT
from real_video.dataset import digest
from real_video.import_masks import coco_entries, convert_coco
from real_video.segmentation import Label, frames

ROOT = Path("data/real")


def propose(road: np.ndarray) -> tuple[list, str]:
    """Fit one contiguous approach segment. Never bridge separate pavement spans."""
    if road.ndim != 2 or road.dtype != np.bool_ or not road.size:
        raise ValueError("Expected a nonempty boolean road mask")
    h, w = road.shape
    left = road.argmax(axis=1)
    right = w-1-road[:, ::-1].argmax(axis=1)
    width = right-left+1
    valid = ((left > 0) & (right < w-1) & (width >= max(6, .04*w))
             & (road.sum(axis=1) == width))
    runs = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    minimum = max(10, int(np.ceil(.12*h)))
    for start, end in reversed(runs):
        if end < .55*h or end-start < minimum:
            continue
        # Grow from the near end. A branch or bend should terminate the fit.
        best = None
        step = max(1, h//50)
        for top in list(range(end-minimum, start, -step))+[start]:
            y = np.arange(top, end)
            edges = np.column_stack((left[y], right[y]))
            design = np.column_stack((y, np.ones(len(y))))
            coeff = np.linalg.lstsq(design, edges, rcond=None)[0]
            fit = design@coeff
            if (coeff[0, 0] >= 0 or coeff[0, 1] <= 0
                    or np.max(np.abs(fit-edges)) > max(2, .022*w)):
                break
            # Shift both lines inward by the worst outward error plus rounding margin.
            fit[:, 0] += max(0, (edges[:, 0]-fit[:, 0]).max())+1
            fit[:, 1] -= max(0, (fit[:, 1]-edges[:, 1]).max())+1
            if (fit[:, 1]-fit[:, 0] < 2).any():
                break
            (a, b), (c, d) = np.rint(fit[[0, -1]]).astype(int)
            best = [[a, top], [b, top], [d, end-1], [c, end-1]]
        if best:
            polygon = np.asarray(best, np.int32)
            drawn = cv2.fillPoly(np.zeros_like(road, np.uint8), [polygon], 1)
            if not np.any(drawn & ~road):
                return polygon.tolist(), "partial" if best[0][1] > start or len(runs)>1 else "fit"
    return [], "manual"


def jobs(root: Path, snapshot: Path):
    registry = json.loads((snapshot/"registry.json").read_bytes())
    rows = {}
    for line in (snapshot/"samples.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row["dataset"] in ("roads_01", "roads_02") and row.get("instances"):
            rows[row["source"]] = row
    for dataset in ("roads_01", "roads_02"):
        for f in sorted((root/"incoming"/dataset).glob("*/_annotations.coco.json")):
            if digest(f) != registry["sources"][dataset]["documents"][f.relative_to(root).as_posix()]:
                raise ValueError(f"Changed annotations: {f}")
            for path, meta, data in coco_entries(f):
                row = rows.pop(path.relative_to(root).as_posix(), None)
                if row:
                    yield path, row, meta, data
    if rows:
        raise ValueError("Missing source annotations")


def suggestion(task, output: Path) -> dict:
    path, row, meta, data = task
    if digest(path) != row["sha256"]:
        raise ValueError(f"Changed source: {path}")
    with Image.open(path) as im:
        if im.getexif().get(274, 1) != 1 or im.size != (meta["width"], meta["height"]):
            raise ValueError(f"Check source orientation: {path}")
        image = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    road = convert_coco(image.shape[:2], data, "road", {"flags": []}) == 2
    points, reason = propose(road)
    contours, _ = cv2.findContours(road.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    outlines = [cv2.approxPolyDP(c, 1., True).reshape(-1, 2).tolist() for c in contours]
    view = image.copy()
    cv2.drawContours(view, contours, -1, (0, 165, 255), 2)
    if points:
        cv2.fillPoly(view, [np.int32(points)], (40, 230, 60))
    thumb = cv2.addWeighted(view, .58, image, .42, 0)
    size = (360, max(1, round(360*image.shape[0]/image.shape[1])))
    if not cv2.imwrite(str(output/f"{row['id']}.jpg"), cv2.resize(thumb, size)):
        raise OSError("Preview write failed")
    return dict(id=row["id"], source=row["source"], sha256=row["sha256"],
                shortlist=bool(row.get("selection")), edge_shape=row["edge_shape"],
                points=points, outlines=outlines, reason=reason)


def build(root: Path, snapshot: Path, output: Path):
    output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(lambda task: suggestion(task, output), jobs(root, snapshot)))
    if not rows:
        raise ValueError("No eligible roads")
    rows.sort(key=lambda r: (not r["shortlist"], not r["points"], r["edge_shape"] != "straight_candidate", r["id"]))
    with (output/"queue.jsonl").open("w", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    print(Counter(r["reason"] for r in rows))


def warning_rows(outlines: list, shape: tuple) -> np.ndarray:
    """Flag split spans, abrupt edge motion and changing edge slopes for inspection."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if not outlines:
        return np.zeros(h, bool)
    cv2.fillPoly(mask, [np.int32(p) for p in outlines], 1)
    edges = np.column_stack((mask.argmax(1), w-1-mask[:, ::-1].argmax(1)))
    count = mask.sum(1)
    active = count > 0
    flags = active & (edges[:, 1]-edges[:, 0]+1 > count)
    for step in {1, max(2, h//16)}:
        if h <= 2*step:
            continue
        delta = edges[2*step:]-2*edges[step:-step]+edges[:-2*step]
        flags[step:-step] |= (active[2*step:] & active[step:-step] & active[:-2*step]
                              & (np.max(np.abs(delta), axis=1) > max(3, .03*w)))
    return flags


class RoadEditor(Editor):
    """Keep proposed geometry outside the editable document until explicitly loaded."""

    def __init__(self, image, label, row, output):
        super().__init__(image, label)
        self.row = row
        self.rejection = output/f"{int(row['id'])}.rejected"
        self.warnings = np.flatnonzero(warning_rows(row["outlines"], image.shape))
        pts = row["points"]
        self.short = bool(pts and pts[2][1]-pts[0][1]+1 < image.shape[0]*.2)

    def key(self, key, previous=None):
        draft = self.draft
        if key == "p":
            if not self.row["points"] or draft.points or draft.doc["polygons"] or self.label.original:
                raise ValueError("P requires a suggestion and an unsaved empty image")
            draft.begin()
            draft.points = [p.copy() for p in self.row["points"]]
            draft.tool = 1
            draft.finish()
            draft.doc["provenance"] = "visual_draft"
            self.message = "Check endpoints and both edges before B"
            self.redraw = True
            return
        if key == "n":
            if draft.points or draft.doc != self.label.doc or self.label.original:
                raise ValueError("Cannot reject saved or edited work. R reverts unsaved edits.")
            self.rejection.write_text(self.row["sha256"], encoding="ascii")
            return "d"
        action = super().key(key, previous)
        if key in ("s", "b"):
            self.rejection.unlink(missing_ok=True)
        return action

    def render(self, name):
        canvas = super().render(name)
        if self.show:
            for y in self.warnings:
                start = round(y*self.view.scale+self.view.offset[1])
                cv2.line(canvas[:HEIGHT], (5, start), (5, start+round(self.view.scale)),
                         (50, 50, 255), 5)
            for outline in self.row["outlines"]:
                cv2.polylines(canvas[:HEIGHT], [self.view.project(outline)], True, (0, 165, 255), 2)
            if self.row["points"] and not self.draft.doc["polygons"] and not self.draft.points:
                pts = self.view.project(self.row["points"])
                cv2.polylines(canvas[:HEIGHT], [pts], True, (50, 255, 60), 2)
        if not self.message and not self.draft.points and self.draft.doc == self.label.doc:
            canvas[HEIGHT+97:] = (39, 34, 25)
            state = "rejected" if self.rejection.exists() else self.row["reason"]
            if self.short:
                state += " SHORT"
            cv2.putText(canvas, f"{state} | Orange pavement | Green suggestion | P load | N reject | D skip | B save reviewed",
                        (10, HEIGHT+113), 0, .51, (90, 220, 250), 1, cv2.LINE_AA)
        return canvas


def open_editor(root: Path, output: Path, row: dict) -> tuple[Path, RoadEditor]:
    path = (root/row["source"]).resolve()
    if not path.is_relative_to((root/"incoming").resolve()) or digest(path) != row["sha256"]:
        raise ValueError("Stale or invalid queue source")
    frame = next(frames(path))
    label = Label(row["sha256"], frame, root/"annotations/segmentation_v1")
    return path, RoadEditor(frame.image, label, row, output)


def review(root: Path, output: Path, start: int):
    rows = [json.loads(line) for line in (output/"queue.jsonl").read_bytes().splitlines()]
    cursor = output/"position.txt"
    index = int(cursor.read_text()) if start is None and cursor.exists() else (start or 0)
    if not 0 <= index < len(rows):
        raise ValueError("Start outside queue")
    title = "13.2J.10 | Road review"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    try:
        while index < len(rows):
            row = rows[index]
            path, editor = open_editor(root, output, row)
            cursor.write_text(str(index), encoding="ascii")
            cv2.setMouseCallback(title, editor.mouse)
            while True:
                if editor.redraw:
                    cv2.imshow(title, editor.render(f"{index}/{len(rows)-1} ID {row['id']}"))
                    editor.redraw = False
                code = cv2.waitKey(40)
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    return
                if code == -1:
                    continue
                key = chr(code & 255).lower()
                try:
                    if key in ("s", "b", "n") and digest(path) != row["sha256"]:
                        raise ValueError("Source changed. Rebuild the queue.")
                    action = editor.key(key)
                except (ValueError, OSError) as exc:
                    editor.message, editor.redraw = str(exc), True
                    continue
                if action == "q":
                    return
                if action:
                    index = max(0, index+dict(a=-1, d=1, j=-10, k=10)[action])
                    break
    finally:
        cv2.destroyWindow(title)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "review"])
    parser.add_argument("--snapshot", type=Path, default=Path("results/ml/intake_j_roads"))
    parser.add_argument("--output", type=Path, default=Path("results/ml/road_review"))
    parser.add_argument("--start", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.action == "build":
        build(ROOT, args.snapshot, args.output)
    else:
        review(ROOT, args.output, args.start)
