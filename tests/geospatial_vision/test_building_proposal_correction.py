import numpy as np
from geospatial_vision.building_candidate_pool import candidate, mask, window
from geospatial_vision.building_proposal_correction import crop, supervised, unique_pool, build_model, objective, infer


def test_proposal_supervision_and_crop():
    rgb = np.zeros((64, 64, 3), np.uint8)
    v = np.ones((64, 64), bool)
    t = np.zeros((64, 64), np.int32)
    t[20:30, 20:30] = 1
    c = candidate(
        t == 1,
        family="sam3",
        source="building",
        representation="mask",
        score=0.8,
    )
    neg = np.zeros_like(v)
    neg[40:50, 40:50] = 1
    d = candidate(
        neg, family="sam3", source="building", representation="mask", score=0.9
    )
    assert len(unique_pool([c, c, d])) == 2
    x, sl, m, binary = crop(c, rgb, v)
    assert x.shape == (5, 96, 96) and m.sum() == 100
    a = list(supervised([c, d], rgb, t, v, 8, np.random.default_rng(731)))
    assert sorted(float(z[2]) for z in a) == [0.0, 1.0]
    assert sum(z[3] for z in a) == 1


def test_proposal_training_and_inference():
    import pytest

    torch = pytest.importorskip("torch")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    net = build_model()
    x = torch.zeros(2, 5, 96, 96)
    x[:, 4] = 1
    x[:, 3, 30:60, 30:60] = 1
    raw, q = net(x)
    assert raw.shape == (2, 1, 96, 96) and q.shape == (2, 5)
    loss = objective(raw, q, x, x[:, 3:4], torch.ones(2), torch.ones(2))
    assert torch.isfinite(loss)
    loss.backward()
    assert net.delta.weight.grad is not None
    rgb = np.zeros((64, 64, 3), np.uint8)
    v = np.ones((64, 64), bool)
    m = np.zeros_like(v)
    m[20:30, 20:30] = 1
    c = candidate(
        m, family="sam3", source="building", representation="mask", score=0.8
    )
    out, extra, trace = infer(net, [c, c], rgb, v, "cpu", threshold=0.01)
    assert out.max() == 1 and trace["original"] == 1
