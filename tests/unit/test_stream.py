"""Stream transport and cleanup regressions; no network or camera is opened."""

from unittest.mock import Mock

import numpy as np
import pytest

from asg.serve import stream


@pytest.mark.parametrize("scheme", ["rtsp", "rtsps", "http", "https"])
def test_stream_preserves_network_url_and_releases_on_close(monkeypatch, scheme) -> None:
    source = f"{scheme}://example.invalid/camera/feed"
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    capture = Mock()
    capture.isOpened.return_value = True
    capture.read.return_value = (True, image)
    open_capture = Mock(return_value=capture)
    monkeypatch.setattr(stream.cv2, "VideoCapture", open_capture)
    frames = stream.StreamAdapter(source).frames()
    index, actual_image, name = next(frames)
    assert (index, name) == (0, "frame_00000")
    np.testing.assert_array_equal(actual_image, image)
    frames.close()
    open_capture.assert_called_once_with(source)
    capture.release.assert_called_once()


def test_unopenable_stream_raises_and_releases(monkeypatch) -> None:
    capture = Mock()
    capture.isOpened.return_value = False
    monkeypatch.setattr(stream.cv2, "VideoCapture", lambda _: capture)
    with pytest.raises(OSError, match="Could not open"):
        next(stream.StreamAdapter("missing.mp4").frames())
    capture.release.assert_called_once()


def test_stream_releases_on_read_error(monkeypatch) -> None:
    capture = Mock()
    capture.isOpened.return_value = True
    capture.read.side_effect = RuntimeError("camera read failure")
    monkeypatch.setattr(stream.cv2, "VideoCapture", lambda _: capture)
    with pytest.raises(RuntimeError, match="camera read failure"):
        next(stream.StreamAdapter("unused.mp4").frames())
    capture.release.assert_called_once()
