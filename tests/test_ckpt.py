import torch
from iadu.train import ckpt


def test_save_resume_roundtrip(tmp_path):
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(1, 4):
        opt.zero_grad(); model(torch.randn(3, 4)).sum().backward(); opt.step()
        ckpt.save_checkpoint(tmp_path, step, {"model": model.state_dict(), "opt": opt.state_dict(), "cursor": step * 10}, keep=2)
    expected_next = torch.rand(1)
    # A half-written newer checkpoint must be ignored.
    (tmp_path / "ckpt" / "step_00000009.tmp").mkdir()
    state = ckpt.resume_or_start(tmp_path, "must")
    assert state["step"] == 3 and state["cursor"] == 30
    assert sorted(p.name for p in (tmp_path / "ckpt").glob("step_*")) == ["step_00000002", "step_00000003"]
    # RNG restored to the state at save time of step 3, which preceded the draw above.
    assert torch.equal(torch.rand(1), expected_next)
    m2 = torch.nn.Linear(4, 2); m2.load_state_dict(state["model"])
    assert torch.equal(m2.weight, model.weight)


def test_fresh_and_must(tmp_path):
    assert ckpt.resume_or_start(tmp_path, "auto") is None
    try:
        ckpt.resume_or_start(tmp_path, "must")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("must mode should fail without checkpoint")
