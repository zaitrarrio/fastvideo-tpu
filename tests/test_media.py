import shutil
import subprocess

import numpy as np
import pytest
import torch

from fvtpu.media import Clip, to_uint8_frames, write_outputs

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_to_uint8_frames_layouts():
    t = torch.rand(3, 5, 8, 16)  # [C, T, H, W]
    a = to_uint8_frames(t)
    assert a.shape == (5, 8, 16, 3) and a.dtype == np.uint8
    assert to_uint8_frames(torch.rand(1, 3, 5, 8, 16)).shape == (5, 8, 16, 3)
    assert to_uint8_frames(np.zeros((2, 4, 4, 3), np.float32)).shape == (2, 4, 4, 3)


def test_mp4_with_audio(tmp_path):
    frames = np.random.randint(0, 255, (24, 32, 48, 3), np.uint8)
    audio = np.sin(np.linspace(0, 440 * 2 * np.pi, 32000))[None].repeat(2, 0).astype(np.float32) * 0.3
    files = write_outputs(Clip(frames, 24, audio, 32000), tmp_path)
    assert set(files) == {"video", "audio", "thumbnail"}
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames", "-of", "csv=p=0", str(files["video"])], capture_output=True, text=True).stdout
    assert "video,48,32,24" in probe.replace(" ", "") or "48,32" in probe
    assert "audio" in probe
