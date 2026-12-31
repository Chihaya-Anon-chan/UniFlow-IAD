"""Preemption-safe checkpoints for elastic jobs.

Layout under <run_dir>/ckpt:
    step_00001200/            complete checkpoint (has COMPLETE marker)
        state.pt              rank-0 state: trainable weights, optimizer, scheduler, step, data cursor
        rng_rank{r}.pt        per-rank RNG state
        COMPLETE
    latest                    text file naming the newest complete checkpoint
    step_00001400.tmp/        in-progress write; ignored and cleaned on resume

A checkpoint becomes visible only after every rank has written its part, the
directory is renamed from *.tmp, and `latest` is atomically replaced. The
previous complete checkpoint is kept until the new one is published.
"""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist


def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _world() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _barrier() -> None:
    if _world() > 1:
        dist.barrier()


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save_file(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def save_checkpoint(run_dir: str | Path, step: int, state: dict[str, Any], keep: int = 2) -> Path:
    """Collective: every rank must call. `state` is only used on rank 0."""
    root = Path(run_dir) / "ckpt"
    final = root / f"step_{step:08d}"
    tmp = root / f"step_{step:08d}.tmp"
    if _rank() == 0:
        root.mkdir(parents=True, exist_ok=True)
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
    _barrier()
    _save_file(rng_state(), tmp / f"rng_rank{_rank()}.pt")
    if _rank() == 0:
        _save_file({**state, "step": step, "world_size": _world()}, tmp / "state.pt")
    _barrier()
    if _rank() == 0:
        (tmp / "COMPLETE").write_text(str(step))
        _fsync_dir(tmp)
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        pointer = root / "latest.part"
        pointer.write_text(final.name)
        os.replace(pointer, root / "latest")
        _fsync_dir(root)
        complete = sorted(p for p in root.glob("step_*") if p.is_dir() and (p / "COMPLETE").exists())
        for old in complete[:-keep]:
            shutil.rmtree(old, ignore_errors=True)
    _barrier()
    return final


def find_latest(run_dir: str | Path) -> Path | None:
    root = Path(run_dir) / "ckpt"
    pointer = root / "latest"
    if pointer.exists():
        candidate = root / pointer.read_text().strip()
        if (candidate / "COMPLETE").exists():
            return candidate
    complete = sorted(p for p in root.glob("step_*") if p.is_dir() and (p / "COMPLETE").exists())
    return complete[-1] if complete else None


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load rank-0 state and restore this rank's RNG (falls back to rank 0's if world size changed)."""
    state = torch.load(path / "state.pt", map_location=map_location, weights_only=False)
    rng_file = path / f"rng_rank{_rank()}.pt"
    if not rng_file.exists():
        rng_file = path / "rng_rank0.pt"
    set_rng_state(torch.load(rng_file, weights_only=False))
    return state


def cleanup_partial(run_dir: str | Path) -> None:
    if _rank() == 0:
        for tmp in (Path(run_dir) / "ckpt").glob("step_*.tmp"):
            shutil.rmtree(tmp, ignore_errors=True)
    _barrier()


def resume_or_start(run_dir: str | Path, mode: str) -> dict[str, Any] | None:
    """mode: 'auto' resumes if a complete checkpoint exists, else starts fresh;
    'must' requires one (raises otherwise); 'never' always starts fresh."""
    cleanup_partial(run_dir)
    if mode == "never":
        return None
    latest = find_latest(run_dir)
    if latest is None:
        if mode == "must":
            raise FileNotFoundError(f"no complete checkpoint under {run_dir}/ckpt")
        return None
    return load_checkpoint(latest)
