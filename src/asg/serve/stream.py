"""Video and sequence stream adapter for aerial surveillance pipelines.

Reference: SPEC §10, TASKS Phase 7.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import cv2
import numpy as np


class StreamAdapter:
    """Stream adapter iterating over video files or sequence image directories.

    Attributes:
        source_path: Path to video file (.mp4, .avi) or image folder.
        fps: Target frame rate for playback.
    """

    def __init__(self, source_path: Path | str, fps: float = 15.0) -> None:
        source = str(source_path)
        is_network = source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))
        self.source_path: Path | str = source if is_network else Path(source_path)
        self.fps = fps
        self.is_directory = isinstance(self.source_path, Path) and self.source_path.is_dir()

    def frames(self) -> Generator[tuple[int, np.ndarray, str], None, None]:
        """Yield (frame_index, bgr_image_array, frame_name) from stream source."""
        if self.is_directory:
            valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
            img_files = sorted(
                [f for f in Path(self.source_path).iterdir() if f.suffix.lower() in valid_exts]
            )
            for idx, fpath in enumerate(img_files):
                img = cv2.imread(str(fpath))
                if img is not None:
                    yield idx, img, fpath.name

        else:
            cap = cv2.VideoCapture(str(self.source_path))
            try:
                if not cap.isOpened():
                    raise OSError("Could not open video stream")
                idx = 0
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    yield idx, frame, f"frame_{idx:05d}"
                    idx += 1
            finally:
                cap.release()
