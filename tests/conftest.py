import os

os.environ.setdefault("FVTPU_DEVICE", "cpu")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fvtpu.catalog import Catalog  # noqa: E402
from fvtpu.engines import KIND_MODULES  # noqa: E402
from fvtpu.engines.base import REGISTRY, Engine, Result, register  # noqa: E402
from fvtpu.media import Clip  # noqa: E402

FAKE_CATALOG = {
    "version": "test",
    "engines": {"fake": {"label": "Fake"}},
    "families": [{"id": "fake", "engine": "fake", "label": "Fake", "default_model": "fake-a"}],
    "tasks": {
        "t2v": {"label": "Text to video", "inputs": []},
        "i2v": {"label": "Image to video", "inputs": ["first_image"]},
        "long": {"label": "Long", "inputs": []},
    },
    "knobs": {"tpu.decoder": {"type": "select", "options": [["vae", "VAE"], ["tae", "TAE"]], "default": "vae"}},
    "models": [
        {"id": "fake-a", "engine": "fake", "family": "fake", "tasks": ["t2v", "i2v"], "sizes": [[64, 32], [32, 64]], "default_size": [64, 32],
         "frames": {"grid": "4n+1", "min": 5, "max": 17, "default": 9, "choices": [5, 9, 17]}, "fps": 16, "audio": True,
         "knobs": ["tpu.decoder"], "tpu": {"kind": "fake"}, "studio": {"engine": "fastvideo", "id": "fake-studio"}},
        {"id": "fake-long", "engine": "fake", "family": "fake", "tasks": ["long"], "sizes": [[64, 32]], "default_size": [64, 32],
         "frames": {"grid": "12n+9", "min": 9, "max": 33, "default": 21}, "fps": 16, "tpu": {"kind": "causal-fake"}},
    ],
}


@register
class FakeEngine(Engine):
    kind = "fake"
    loads = 0

    def load(self, progress):
        FakeEngine.loads += 1

    def generate(self, job, progress):
        progress.set("denoising", step=1, total_steps=1)
        frames = np.full((job.frames, job.height, job.width, 3), job.seed % 255, np.uint8)
        audio = np.zeros((2, 16000), np.float32) if job.model.audio else None
        return Result(Clip(frames, job.model.fps, audio, 16000 if audio is not None else None), {"denoise_s": 0.0}, self.command(job))


REGISTRY["causal-fake"] = FakeEngine
KIND_MODULES.setdefault("fake", __name__)
KIND_MODULES.setdefault("causal-fake", __name__)


@pytest.fixture
def fake_catalog():
    return Catalog(FAKE_CATALOG)
