"""CPU tests of the strands executor with a fake Neuron backend: row grouping by shared state,
the readout arithmetic, row packing, and the copy layout. Needs strands_decider installed."""
import json
import sys
import types

import numpy as np
import pytest

pytest.importorskip("strands_decider")

from strands_decider.core.readout import readout_logits  # noqa: E402

from infinity_v3_neuron import strands  # noqa: E402

H = 16


class FakeBackend:
    tp = 4
    warm_s: dict = {}
    takes_images = False

    def __init__(self):
        self.calls = []
        self.applies_readout = True

    def forward(self, state, questions):
        self.calls.append((list(state), [list(q) for q in questions]))
        rng = np.random.default_rng(len(state) * 1000 + sum(len(q) for q in questions))
        return rng.standard_normal((len(questions), H)).astype(np.float32)


@pytest.fixture
def executor(monkeypatch):
    weight = np.random.default_rng(1).standard_normal((255, H)).astype(np.float32)
    fake = FakeBackend()
    neuron = types.ModuleType("strands_decider.backends.neuron")
    neuron.load_backend = lambda path, max_length: fake
    monkeypatch.setitem(sys.modules, "strands_decider.backends.neuron", neuron)
    monkeypatch.setattr("strands_decider.core.load_readout", lambda path: weight)
    ex = strands.StrandsExecutor("/x", {"executor": "strands"}, {"max_input_length": 8192}, "decision")
    return ex, fake, weight


def payload(rows, prefixes, ks):
    ids = np.concatenate([np.asarray(r, dtype=np.int64) for r in rows])
    cu = np.cumsum([0] + [len(r) for r in rows])
    offs = np.cumsum([0] + ks)
    return {"batch_size": len(rows), "layout": "flat", "input_ids": ids, "cumulative_seq_lengths": cu,
            "prefix_lengths": np.asarray(prefixes), "marker_offsets": offs,
            "markers": np.concatenate([np.arange(k) for k in ks]), "image_refs": np.zeros(0, dtype=np.int64)}


def test_groups_by_state_and_applies_the_core_readout(executor):
    ex, fake, weight = executor
    s1, s2 = [2, 105, 7, 8], [2, 105, 9]
    rows = [s1 + [11, 12], s1 + [13], s2 + [14, 15, 16], s1 + [17]]
    out = ex._decide(payload(rows, [4, 4, 3, 4], [2, 5, 3, 255]))
    # consecutive same-state rows share a call; a later repeat of s1 is its own call
    assert fake.calls == [(s1, [[11, 12], [13]]), (s2, [[14, 15, 16]]), (s1, [[17]])]
    assert out.shape == (4, 256) and (out[:, -1] == 1).all()
    h = FakeBackend().forward(s1, [[11, 12], [13]])
    z = readout_logits(weight, h)
    assert np.array_equal(out[0, :2], z[0, :2]) and np.array_equal(out[1, :5], z[1, :5])
    assert (out[0, 2:255] == 0).all()
    assert fake.applies_readout is False


def test_warmup_rows_and_images(executor):
    ex, _, _ = executor
    probe = {"batch_size": 2, "layout": "padded", "marker_offsets": np.zeros(3, dtype=np.int64)}
    assert ex._decide(probe).shape == (2, 1)
    p = payload([[2, 3, 4]], [2], [2])
    p["image_refs"] = np.asarray([0, 1, 0])
    with pytest.raises(ValueError, match="vision"):
        ex._decide(p)


def test_images_go_to_forward_patches(executor):
    """Rows with images call forward_patches with each image's (placeholder start, grid, HWC
    patches); rows sharing a state but not its images are separate passes."""
    ex, fake, _ = executor
    seen = []
    fake.takes_images = True
    fake.forward_patches = lambda state, qs, imgs: seen.append((list(state), qs, imgs)) or (
        fake.forward(state, qs))
    s = [2, 105, 9, 9, 9, 9, 7]
    rows = [s + [11], s + [12], s + [13]]
    p = payload(rows, [7, 7, 7], [2, 2, 2])
    pix_a = np.arange(9 * 768, dtype=np.float32) / 1e4
    pix_b = pix_a[::-1].copy()
    p["image_refs"] = np.asarray([0, 2, 0, 1, 2, 0, 2, 2, 1])
    p["image_grids"] = np.asarray([3, 3, 3, 3])
    p["image_pixel_offsets"] = np.asarray([0, len(pix_a), 2 * len(pix_a)])
    p["image_pixels"] = np.concatenate([pix_a, pix_b])
    ex._decide(p)
    assert [x[1] for x in seen] == [[[11], [12]], [[13]]]
    (start, r, c, patches) = seen[0][2][0]
    assert (start, r, c) == (2, 3, 3) and patches.shape == (9, 768)
    assert np.array_equal(patches.reshape(-1), pix_a)
    assert np.array_equal(seen[1][2][0][3].reshape(-1), pix_b)


def test_copy_layout():
    groups = strands.process_groups({"executor": "strands", "cores": 8, "lnc": 1, "cores_per_copy": 4, "cpusets": ["0-3", "4-7"]})
    assert [g["env"]["STRANDS_NEURON_CORES"] for g in groups] == ["0-3", "4-7"]
    assert len({g["env"]["NEURON_RT_ROOT_COMM_ID"] for g in groups}) == 2
    assert [g["env"]["INFINITY_NEURON_STRANDS_CPUS"] for g in groups] == ["0-3", "4-7"]
    assert strands._parse_cpus("0-2,5") == {0, 1, 2, 5}
    assert all(g["env"]["OMP_NUM_THREADS"] == "1" and g["env"]["STRANDS_NEURON_HOST_BLAS_THREADS"] == "1"
               for g in groups)
    for bad in ({"cores_per_copy": 3}, {"cores_per_copy": 4, "core_offset": 2}):
        with pytest.raises(ValueError):
            strands.process_groups({"executor": "strands", "cores": 8, **bad})
