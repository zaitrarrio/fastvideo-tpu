import pytest

from fvtpu.catalog import Catalog, JobError


def test_validate_defaults(fake_catalog):
    job = fake_catalog.validate({"model": "fake-a", "prompt": "a fox", "seed": 3})
    assert (job.task, job.width, job.height, job.frames, job.seed) == ("t2v", 64, 32, 9, 3)
    assert job.options == {"tpu.decoder": "vae"}


def test_studio_id_alias(fake_catalog):
    assert fake_catalog.validate({"model": "fake-studio", "prompt": "x"}).model.id == "fake-a"


@pytest.mark.parametrize("patch,why", [
    ({"model": "nope"}, "unknown model"),
    ({"task": "long"}, "does not do"),
    ({"width": 100}, "not a size"),
    ({"frames": 10}, "grid"),
    ({"frames": 21}, "between"),
    ({"prompt": ""}, "empty"),
    ({"task": "i2v"}, "needs inputs.first_image"),
    ({"inputs": {"audio": {"b64": ""}}}, "takes no inputs.audio"),
    ({"options": {"steps": 3}}, "no knob"),
    ({"options": {"decoder": "x"}}, "must be one of"),
    ({"negative_prompt": "blurry"}, "no negative"),
    ({"shots": [{"prompt": "a"}]}, "no shots"),
])
def test_refusals(fake_catalog, patch, why):
    job = {"model": "fake-a", "prompt": "a fox"}
    job.update(patch)
    with pytest.raises(JobError, match=why):
        fake_catalog.validate(job)


def test_short_and_full_knob_names(fake_catalog):
    a = fake_catalog.validate({"model": "fake-a", "prompt": "x", "options": {"decoder": "tae"}})
    b = fake_catalog.validate({"model": "fake-a", "prompt": "x", "options": {"tpu.decoder": "tae"}})
    assert a.options == b.options == {"tpu.decoder": "tae"}


def test_repo_catalog_is_consistent():
    c = Catalog.load()
    assert len(c.models) >= 39
    for m in c.models.values():
        assert m.tpu["kind"] in ("h3", "ltx", "wan", "causal"), m.id


def test_media_by_path_only_for_the_cli(fake_catalog):
    inp = {"model": "fake-a", "task": "i2v", "prompt": "x", "inputs": {"first_image": {"path": "/etc/passwd"}}}
    with pytest.raises(JobError, match="only for the local CLI"):
        fake_catalog.validate(inp)
    assert fake_catalog.validate(inp, local_files=True).inputs["first_image"] == {"path": "/etc/passwd"}
