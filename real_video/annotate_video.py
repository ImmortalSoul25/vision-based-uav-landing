"""Interactive keyframe labeling and headless contact-sheet review."""

import argparse
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from real_video.annotations import Annotations, TOOLS, VISIBILITY, new_label
from real_video.dataset import load
from real_video.video_reader import Frame, VideoReader

COLORS = dict(left=(80, 240, 90), right=(240, 205, 55), threshold=(0, 185, 255),
              polygon=(230, 140, 245), corners=(255, 255, 255))


def pixel(x: int, y: int, display: tuple, original: tuple) -> list[int]:
    """Map display pixel centers into the decoded image, including both endpoints."""
    return [round(v*(size-1)/max(1, span-1)) for v, span, size in zip((x,y), display, original)]


def paint(frame: Frame, label: dict, width: int) -> np.ndarray:
    h, w = frame.image.shape[:2]
    height = round(width*h/w)
    view = cv2.resize(frame.image, (width, height), interpolation=cv2.INTER_AREA)
    for tool in ("polygon", "left", "right", "threshold", "corners"):
        pts = np.array([pixel(x, y, (w, h), (width, height)) for x, y in label[tool]], np.int32)
        if len(pts) > 1 and tool != "corners":
            cv2.polylines(view, [pts], tool == "polygon", COLORS[tool], 2, cv2.LINE_AA)
        for point in pts:
            cv2.circle(view, tuple(point), 3, COLORS[tool], -1)
    return view


def preview(path: Path, book: Annotations, output: Path) -> None:
    """Verify frame identity and render labels without any detector overlay."""
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    with VideoReader(path) as reader:
        for frame in reader:
            if frame.index not in book.labels:
                continue
            label = book.labels[frame.index]
            if abs(label["timestamp_s"]-frame.seconds) > 1e-6 or label["clock"] != frame.clock:
                raise ValueError("Annotation clock differs from decoder")
            view = paint(frame, label, min(960, frame.image.shape[1]))
            title = f"{book.header['clip']}   #{frame.index}   {frame.seconds:.3f}s   {label['visibility']}   {label['provenance']}"
            canvas = cv2.copyMakeBorder(view, 36, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(canvas, title, (9, 24), 0, .56, (240, 240, 240), 1, cv2.LINE_AA)
            if not cv2.imwrite(str(output / f"{frame.index:06d}.jpg"), canvas):
                raise OSError("Cannot write annotation preview")
            seen.add(frame.index)
    if seen != set(book.labels):
        raise ValueError("Missing source frames")
    print(f"Verified {len(seen)} keyframes in {output}")


class Draft:
    """Changes are local to one frame until the user saves."""

    def __init__(self, label: dict):
        self.label = deepcopy(label)
        self.history = []
        self.tool = "left"

    def change(self, key: str, value) -> None:
        self.history.append(deepcopy(self.label))
        self.label[key] = value
        self.label["provenance"] = "manual"
        if key == "threshold":
            self.label["threshold_visible"] = True if value else None
        if key == "visibility" and value == "absent":
            self.label["threshold_visible"] = False

    def undo(self):
        if self.history:
            self.label = self.history.pop()


def edit(path: Path, book: Annotations, start: int) -> None:
    total = book.video["frames"]
    if not 0 <= start < total:
        raise ValueError("Frame outside video")
    title = "Runway keyframes"
    width = 1080
    height = round(width*book.video["height"]/book.video["width"])
    playing = False
    current = None
    message = ""
    reader = None
    index = start

    def click(event, x, y, flags, param):
        nonlocal playing
        if current is None:
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            draft.undo()
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= y < height and 0 <= x < width:
            playing = False
            pt = pixel(x, y, (width, height), current.image.shape[1::-1])
            draft.change(draft.tool, draft.label[draft.tool] + [pt])

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            if current is None or current.index != index:
                if current is None or current.index > index:
                    if reader:
                        reader.capture.release()
                    reader = VideoReader(path)
                    stream = iter(reader)
                current = next((f for f in stream if f.index == index), None)
                if current is None:
                    raise ValueError("Missing source frame")
                draft = Draft(book.labels.get(index, new_label(current)))
                message = ""
            view = paint(current, draft.label, width)
            canvas = cv2.copyMakeBorder(view, 0, 112, 0, 0, cv2.BORDER_CONSTANT, value=(34, 25, 18))
            status = "edited" if draft.history else "saved" if index in book.labels else "unlabeled"
            lines = [
                f"{book.header['clip']}   #{index}   {current.seconds:.3f}s   {status}   {draft.tool.upper()}   {draft.label['visibility']}   threshold {draft.label['threshold_visible']}",
                "1 left    2 right    3 threshold    4 polygon    5 corners    V visibility    T threshold visibility    U undo    X clear tool",
                "A/D frame    J/K second    [ ] labels    Space play/pause    S save    R revert    Q quit",
                message or "Click points in order. Right-click undoes. Use V to select partial, full, absent or uncertain."
            ]
            for n, text in enumerate(lines):
                cv2.putText(canvas, text, (12, height+23+25*n), 0, .52,
                            COLORS[draft.tool] if not n else (235, 235, 235), 1, cv2.LINE_AA)
            cv2.imshow(title, canvas)
            code = cv2.waitKey(max(1, round(1000/reader.fps)) if playing else 35)
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if code == -1 and not playing:
                continue
            key = chr(code & 255).lower() if code != -1 else "d"
            if code != -1 and key != " ":
                playing = False
            if key in "12345":
                draft.tool = TOOLS[int(key)-1]
            elif key == "u":
                draft.undo()
            elif key == "x":
                draft.change(draft.tool, [])
            elif key == "v":
                draft.change("visibility", VISIBILITY[(VISIBILITY.index(draft.label["visibility"])+1)%4])
            elif key == "t":
                states = (None, True, False)
                draft.change("threshold_visible", states[(states.index(draft.label["threshold_visible"])+1)%3])
            elif key == "s":
                try:
                    book.save(draft.label, current)
                    draft.history.clear()
                    message = "Saved"
                except (ValueError, OSError) as error:
                    message = str(error)
            elif key == "r":
                draft = Draft(book.labels.get(index, new_label(current)))
                message = "Reverted"
            elif draft.history:
                playing = False
                message = "Save with S or revert with R before leaving this frame"
            elif key == "q":
                break
            elif key == " ":
                playing = not playing
            elif key in "[]":
                choices = sorted(book.labels)
                if key == "[":
                    index = max((i for i in choices if i < index), default=index)
                else:
                    index = min((i for i in choices if i > index), default=index)
            elif key in "adjk":
                step = round(reader.fps) if key in "jk" else 1
                index = min(total-1, max(0, index + (step if key in "dk" else -step)))
                if index == total-1:
                    playing = False
    finally:
        if reader:
            reader.capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("--start", type=int)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    record = load(args.clip)
    target = "whole_track" if record["surface"] == "athletic_track" else "runway"
    book = Annotations(record, target)
    path = Path(record["path"])
    if args.preview:
        from real_video.evaluate_video import next_output
        preview(path, book, next_output(args.clip+"_labels"))
    else:
        edit(path, book, args.start if args.start is not None else max(book.labels, default=0))


if __name__ == "__main__":
    main()
