import copy
import json
import numpy as np
import pytest
import torch

from geospatial_vision.building_learning import instance_targets
from geospatial_vision.building_robust_learning import (
    triage_policy,
    reliability_maps,
    robust_loss,
    choose_robust_origin,
    update_ema,
)
from geospatial_vision.building_epoch_checkpoint import save_epoch, load_epoch


def test_triage_weights_never_approve_or_weight_validation():
    rows = [
        {
            "id": str(i),
            "region": str(i),
            "split": "train" if i < 2 else "validation",
        }
        for i in range(3)
    ]
    ds = {"fingerprint": "f", "samples": rows}
    audit = {
        "schema": "adaptation-data-audit-1",
        "dataset": "f",
        "sha256": "a",
        "rows": [
            {"id": r["id"], "review_image": r["id"] + ".png"} for r in rows
        ],
    }
    triage = {
        "schema": "building-reference-triage-1",
        "dataset": "f",
        "source_audit_sha256": "a",
        "audit_hash_verified": True,
        "image_hashes_verified": 3,
        "rows": [
            {
                **r,
                "image": r["id"] + ".png",
                "overlay_unexpected_pixels": 0,
                "flags": [] if i == 0 else ["edge_shift_sensitivity"],
            }
            for i, r in enumerate(rows)
        ],
    }
    policy = triage_policy(ds, audit, triage)
    assert set(policy["rows"]) == {"0", "1"}
    assert policy["rows"]["0"]["weight"] == 0.85
    assert policy["rows"]["1"]["ignore_boundary_px"] == 2
    assert (
        not policy["rows"]["1"]["topology"]
        and not policy["human_review_complete"]
    )
    assert not policy["validation_weighted"]
    triage["rows"][0]["image"] = "wrong.png"
    with pytest.raises(ValueError):
        triage_policy(ds, audit, triage)


def example():
    ids = np.zeros((64, 64), np.int32)
    ids[10:52, 10:52] = 1
    ids[24:35, 24:35] = 0
    ids[4:8, 4:8] = 2
    return ids, instance_targets((ids > 0).astype(np.uint8), ids)


def test_ignore_band_has_exactly_zero_gradient_all_heads():
    ids, y = example()
    policy = {"weight": 0.65, "ignore_boundary_px": 2, "topology": False}
    r = reliability_maps(y, ids, policy)
    assert not r[1].any() and not r[2].any() and r[3].any()
    raw = torch.randn((1, 3, 64, 64), requires_grad=True)
    loss = robust_loss(
        raw,
        torch.tensor(y[None]),
        torch.tensor(r[None]),
        teacher=torch.ones_like(raw) * 10,
        ema_weight=0.05,
    )
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()
    assert not raw.grad[0, :, r[0] == 0].any()
    assert raw.grad[0, :, r[0] > 0].abs().sum() > 0


def test_quality_weights_actually_scale_loss_and_topology_support():
    ids, y = example()
    a = reliability_maps(
        y, ids, {"weight": 1.0, "ignore_boundary_px": 0, "topology": True}
    )
    b = reliability_maps(
        y, ids, {"weight": 0.35, "ignore_boundary_px": 0, "topology": True}
    )
    raw = torch.zeros((1, 3, 64, 64), requires_grad=True)
    ta = torch.tensor(y[None])
    la = robust_loss(raw, ta, torch.tensor(a[None]))
    lb = robust_loss(raw, ta, torch.tensor(b[None]))
    assert lb.item() == pytest.approx(0.35 * la.item(), rel=1e-5)
    assert a[2, 29, 29] == 1
    la.backward()
    assert raw.grad[0, 0, 29, 29] > 0
    rng = np.random.default_rng(731)
    for _ in range(40):
        yy, xx = choose_robust_origin(y, a, 32, rng)
        assert 0 <= yy <= 32 and 0 <= xx <= 32


def test_ema_tracks_parameters_without_training_teacher():
    student = torch.nn.Linear(2, 1)
    teacher = copy.deepcopy(student).requires_grad_(False)
    before = teacher.weight.clone()
    with torch.no_grad():
        student.weight.add_(2)
    update_ema(teacher, student, 0.75)
    torch.testing.assert_close(teacher.weight, before + 0.5)
    assert not teacher.weight.requires_grad


def test_epoch_checkpoint_exact_optimizer_rng_and_bounded_retention(tmp_path):
    torch.manual_seed(731)
    model = torch.nn.Linear(2, 1)
    optim = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=1, gamma=0.9)
    rng = np.random.default_rng(731)

    def step(m, o, s, n):
        x = torch.rand((3, 2)) * float(n.random())
        o.zero_grad()
        m(x).square().mean().backward()
        o.step()
        s.step()

    step(model, optim, scheduler, rng)
    state = {
        "epoch": 1,
        "network": model.state_dict(),
        "optimizer": optim.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": json.dumps(rng.bit_generator.state),
    }
    root = tmp_path / "checkpoints"
    save_epoch(root, "key", state, 1)
    step(model, optim, scheduler, rng)
    expected = copy.deepcopy(model.state_dict())
    restored = load_epoch(root, "key")
    other = torch.nn.Linear(2, 1)
    o = torch.optim.AdamW(other.parameters(), lr=0.01)
    sch = torch.optim.lr_scheduler.StepLR(o, step_size=1, gamma=0.9)
    n = np.random.default_rng()
    other.load_state_dict(restored["network"])
    o.load_state_dict(restored["optimizer"])
    sch.load_state_dict(restored["scheduler"])
    torch.set_rng_state(restored["torch_rng"])
    n.bit_generator.state = json.loads(restored["numpy_rng"])
    step(other, o, sch, n)
    for k, v in expected.items():
        torch.testing.assert_close(other.state_dict()[k], v, rtol=0, atol=0)
    save_epoch(root, "key", {"epoch": 2}, 2)
    save_epoch(root, "key", {"epoch": 3}, 3)
    assert sorted(p.name for p in root.iterdir()) == [
        "epoch-0002",
        "epoch-0003",
    ]
    with pytest.raises(ValueError):
        load_epoch(root, "different")
    with (root / "epoch-0003/state.pt").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError):
        load_epoch(root, "key")
