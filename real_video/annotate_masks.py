"""Interactive mask editor for a still, a directory of stills or one video."""

import argparse
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from real_video.dataset import digest
from real_video.segmentation import (CLASSES, COLORS, MOVIES, ROOT, Label, check_polygon,
                                     export, frames, overlay, rasterize, sources)

WIDTH, HEIGHT = 1040, 550


class Draft:
    """Undo and redo include the unfinished outline as well as completed polygons."""

    def __init__(self, doc: dict):
        self.doc = deepcopy(doc)
        self.points = []
        self.history = []
        self.future = []
        self.tool = 1

    def begin(self):
        self.history.append((deepcopy(self.doc), deepcopy(self.points)))
        self.future.clear()
        self.doc["status"] = "draft"

    def undo(self, redo=False):
        src, dst = (self.future, self.history) if redo else (self.history, self.future)
        if src:
            dst.append((self.doc, self.points))
            self.doc, self.points = src.pop()

    def finish(self):
        check_polygon(self.points, self.doc["width"], self.doc["height"])
        self.begin()
        self.doc["polygons"].append(dict(class_id=self.tool, points=self.points))
        if self.tool == 1:
            self.doc["visibility"] = "visible"
        self.points = []

    def copy_previous(self, previous: dict):
        if (self.doc["polygons"] or self.points or self.doc["frame"] <= previous["frame"]
                or any(self.doc[k] != previous[k] for k in ("sha256", "width", "height"))
                or not previous["polygons"]):
            raise ValueError("Copy requires an empty frame and an earlier outline from this clip")
        self.begin()
        self.doc.update(polygons=deepcopy(previous["polygons"]), copied_from=previous["frame"],
                        visibility="unknown", fill=255, provenance="copied")


class View:
    """Uniform image-to-canvas transform. The source coordinates never change."""

    def __init__(self, image):
        self.h, self.w = image.shape[:2]
        self.fit = min(WIDTH/self.w, HEIGHT/self.h)
        self.scale = self.fit
        self.offset = (np.array([WIDTH, HEIGHT])-self.scale*np.array([self.w, self.h]))/2

    def project(self, points):
        return np.rint(np.asarray(points)*self.scale+self.offset).astype(np.int32)

    def original(self, x, y):
        i, j = np.rint((np.array([x, y])-self.offset)/self.scale).astype(int).tolist()
        return [i, j] if 0 <= i < self.w and 0 <= j < self.h else None

    def zoom(self, x, y, factor):
        old = self.scale
        self.scale = min(self.fit*32, max(self.fit, self.scale*factor))
        anchor = np.array([x, y])
        self.offset = anchor-(anchor-self.offset)*self.scale/old


class Editor:
    def __init__(self, image, label):
        self.image, self.label = image, label
        self.draft, self.view = Draft(label.doc), View(image)
        self.pan = self.drag = None
        self.message = ""
        self.show = True
        self.redraw = True

    def nearest(self, x, y):
        best, result = 10., None
        for i, p in enumerate(self.draft.doc["polygons"]):
            for j, point in enumerate(self.view.project(p["points"])):
                distance = np.linalg.norm(point-[x, y])
                if distance < best:
                    best, result = distance, (i, j)
        return result

    def mouse(self, event, x, y, flags, _):
        d, v = self.draft, self.view
        if event == cv2.EVENT_MOUSEMOVE and self.drag is None and self.pan is None:
            return
        self.redraw = True
        if event == cv2.EVENT_LBUTTONUP:
            self.drag = None
        if event == cv2.EVENT_MBUTTONUP:
            self.pan = None
        if y >= HEIGHT:
            return
        p = v.original(x, y)
        if event == cv2.EVENT_MOUSEWHEEL:
            v.zoom(x, y, 1.35 if 0 < flags < 2**31 else 1/1.35)
        elif event == cv2.EVENT_MBUTTONDOWN:
            self.pan = np.array([x, y])
        elif event == cv2.EVENT_MOUSEMOVE and self.pan is not None:
            v.offset += np.array([x, y])-self.pan
            self.pan = np.array([x, y])
        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None and p:
            i, j = self.drag
            d.doc["polygons"][i]["points"][j] = p
        elif event == cv2.EVENT_LBUTTONDOWN and p:
            self.message = ""
            if flags & cv2.EVENT_FLAG_CTRLKEY and not d.points:
                # Select in canvas pixels so the tolerance stays constant at any zoom.
                best, hit = 12., None
                for i, poly in enumerate(d.doc["polygons"]):
                    vertices = v.project(poly["points"]).astype(float)
                    for j, (a, b) in enumerate(zip(vertices, np.roll(vertices, -1, axis=0))):
                        edge = b-a
                        t = np.clip(([x, y]-a)@edge/max(edge@edge, 1.), 0, 1)
                        distance = np.linalg.norm(a+t*edge-[x, y])
                        if distance < best and p not in poly["points"]:
                            best, hit = distance, (i, j+1)
                if hit:
                    d.begin()
                    i, j = self.drag = hit
                    d.doc["polygons"][i]["points"].insert(j, p)
                return
            hit = None if d.points or flags & cv2.EVENT_FLAG_SHIFTKEY else self.nearest(x, y)
            d.begin()
            if hit:
                self.drag = hit
            else:
                d.points.append(p)
        elif event == cv2.EVENT_RBUTTONDOWN:
            hit = self.nearest(x, y)
            if d.points:
                d.begin()
                d.points.pop()
            elif hit:
                d.begin()
                i, j = hit
                points = d.doc["polygons"][i]["points"]
                if len(points) <= 3:
                    d.doc["polygons"].pop(i)
                else:
                    points.pop(j)

    def key(self, key, previous=None):
        d = self.draft
        self.redraw = True
        self.drag = self.pan = None
        self.message = ""
        if key in "01234":
            d.tool = (0, 1, 2, 3, 255)[int(key)]
        elif key in ("\r", "\n"):
            d.finish()
        elif key in "uy":
            d.undo(key == "y")
        elif key == "x" and (d.points or d.doc["polygons"]):
            d.begin()
            if d.points:
                d.points = []
            else:
                d.doc["polygons"].pop()
        elif key == "v":
            d.begin()
            states = ["unknown", "visible", "absent"]
            d.doc["visibility"] = states[(states.index(d.doc["visibility"])+1) % 3]
        elif key == "f":
            d.begin()
            d.doc["fill"] = 255-d.doc["fill"]
        elif key == "c":
            if previous is None:
                raise ValueError("No earlier saved frame")
            d.copy_previous(previous)
        elif key == "r":
            self.draft = Draft(self.label.doc)
        elif key == "h":
            self.show = not self.show
        elif key == "z":
            self.view = View(self.image)
        elif key in "+=-":
            self.view.zoom(WIDTH/2, HEIGHT/2, .75 if key == "-" else 4/3)
        elif key in "sb":
            if d.points:
                raise ValueError("Press Enter to close the polygon or X to discard it")
            self.label.save(dict(d.doc, status="reviewed" if key == "b" else "draft"))
            d.doc = deepcopy(self.label.doc)
            d.history.clear()
            d.future.clear()
            self.message = "Saved " + d.doc["status"]
        elif key in "adqjk":
            if d.points or d.doc != self.label.doc:
                raise ValueError("Save (S/B) or revert (R) before leaving")
            return key

    def render(self, name):
        d, v = self.draft, self.view
        image = self.image
        error = ""
        if self.show:
            try:
                image = overlay(image, rasterize(d.doc))
            except ValueError as exc:
                error = str(exc)
        matrix = np.column_stack((np.eye(2)*v.scale, v.offset))
        canvas = cv2.warpAffine(image, matrix, (WIDTH, HEIGHT), borderValue=(24, 23, 22))
        if self.show:
            for poly in d.doc["polygons"]+[dict(points=d.points, class_id=d.tool)]:
                if not poly["points"]:
                    continue
                points = v.project(poly["points"])
                color = COLORS[poly["class_id"]]
                cv2.polylines(canvas, [points], poly["points"] is not d.points, color, 2)
                for point in points:
                    cv2.circle(canvas, tuple(point), 4, (255, 255, 255), -1)
        canvas = cv2.copyMakeBorder(canvas, 0, 124, 0, 0, cv2.BORDER_CONSTANT, value=(39, 34, 25))
        state = "edited" if d.points or d.doc != self.label.doc else d.doc["status"]
        lines = [f"{name[:34]}  #{d.doc['frame']}    {state}    {d.doc['visibility']}    "
                 f"Tool: {CLASSES[d.tool]}   Unpainted: {CLASSES[d.doc['fill']]}",
                 "0 background    1 target    2 other pavement    3 aircraft    4 ignore    Enter close    X discard last",
                 "Ctrl-click edge insert   Drag vertex   Right-click remove   Wheel zoom   Middle pan   Z reset   H overlay   U/Y undo/redo",
                 "V visibility   F unpainted   C copy earlier   S draft   B reviewed   R revert   A/D step   J/K +/-10   Q exit",
                 self.message or error or "Mark the full intended surface, including interior paint. Leave unknowns ignored."]
        for i, line in enumerate(lines):
            cv2.putText(canvas, line, (10, HEIGHT+21+23*i), 0, .5,
                        (90, 220, 250) if i in (0, 4) else (235, 235, 235), 1, cv2.LINE_AA)
        return canvas


def edit(source: Path, start: int = 0, root: Path = ROOT):
    files = sources(source)
    movie = files[0].suffix.lower() in MOVIES
    if start < 0 or (not movie and start >= len(files)):
        raise ValueError("Start outside source")
    title = "13.2I  |  Surface masks"
    index, stream, current = start, None, None
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            path = files[0 if movie else index]
            if not movie or current is None or current.index > index:
                if stream is not None:
                    stream.close()
                stream = frames(path)
                sha = digest(path)
                current = next(stream)
            if movie:
                while current.index < index:
                    following = next(stream, None)
                    if following is None:
                        if start == index and current.index < start:
                            raise ValueError("Start outside video")
                        index = current.index
                        break
                    current = following
            label = Label(sha, current, root)
            editor = Editor(current.image, label)
            cv2.setMouseCallback(title, editor.mouse)
            while True:
                if editor.redraw:
                    cv2.imshow(title, editor.render(path.name))
                    editor.redraw = False
                code = cv2.waitKey(40)
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    return
                if code == -1:
                    continue
                key = chr(code & 255).lower()
                try:
                    previous = None
                    if key == "c" and movie:
                        prior = max((int(p.stem) for p in label.path.parent.glob("*.json")
                                     if int(p.stem) < index), default=None)
                        if prior is not None:
                            for f in frames(path):
                                if f.index == prior:
                                    previous = Label(sha, f, root).doc
                                    break
                    if key in "sb" and digest(path) != sha:
                        raise ValueError("Source changed on disk. Reopen")
                    action = editor.key(key, previous)
                except (ValueError, OSError) as exc:
                    editor.message = str(exc)
                    editor.redraw = True
                    continue
                if action == "q":
                    return
                if action:
                    index = max(0, index+dict(a=-1, d=1, j=-10, k=10)[action])
                    if not movie:
                        index = min(index, len(files)-1)
                    break
    finally:
        if stream is not None:
            stream.close()
        cv2.destroyWindow(title)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--export", type=Path, help="Write masks instead of opening the editor")
    parser.add_argument("--include-drafts", action="store_true")
    args = parser.parse_args()
    if args.export:
        export(args.source, args.export, args.include_drafts)
    elif args.include_drafts:
        parser.error("--include-drafts requires --export")
    else:
        edit(args.source, args.start)
