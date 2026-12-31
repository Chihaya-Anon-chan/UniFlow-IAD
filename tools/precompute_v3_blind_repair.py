#!/usr/bin/env python3
"""Offline Zero-Leakage Blind Counterfactual Self-Repair Precomputer for UniFlow-IAD v3 Arm C.

Generates blind counterfactual self-repair PNGs (`sha1(resolved_query_key)[:16].png`) using a
single permanently merged SenseNova-U1.5 LoRA checkpoint (`--peft-adapter ... --merge-peft --same-weight-keep`)
and backfills `blind_repair_path` into v3 JSONL datasets (`uniflow_v3_sft_train.jsonl`,
`v3_source_dev_suite.jsonl`, etc.) for zero-sidecar native `REPAIR -> UND` closed-loop training/eval.

Strict scientific & zero-leakage guarantees:
  1. **Zero GT Mask / Zero Defect-Type Leakage**: NEVER reads GT masks, bounding boxes, defect
     classes, or anomaly labels. Uses ONLY the fixed blind evaluation prompts
     (`DEFAULT_PROMPT_NORM` with sample references or `DEFAULT_PROMPT_NORM_ZERO_SHOT` for 0-shot).
  2. **Strict Source-Only Security Gate**: Every record is validated via
     `iadu.data.v3_source_split.assert_source_only_record()`; any held-out benchmark path/token
     immediately raises `PermissionError` before loading model weights.
  3. **Query-Level Deduplication & Multi-GPU Sharding**: Deduplicates unique query images across
     multiple question types / reasoning modes via `sha1(resolved_query_key)[:16].png`, partitions
     deterministically across `--shard-idx` / `--num-shards`, skips existing non-empty PNGs for
     crash-safe resume, writes PNGs & JSONL atomically, and supports CPU-only `--merge-only`.
  4. **Physically Aligned 1-Step or Multi-Step Blind Repair**:
     - `--ode-steps 1`: 1-step `fast_cgf` blind endpoint `x0_hat` at `t=0.45` (100% physically
       aligned with Pillar 1 CGF inference, fastest throughput).
     - `--ode-steps 4` (default; or any `N >= 2`): unclamped blind `N`-step Euler ODE repair
       (`sample_zero_drift_pil(..., unclamped=True, same_weight_keep=True)`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from iadu.data.v3_source_split import (  # noqa: E402
    DEFAULT_REALIAD_ROOT,
    DEFAULT_VARIETY_ROOT,
    assert_source_only_record,
)
from iadu.fixpoint.fast_cgf import DEFAULT_PROMPT_NORM, compute_cgf_batched  # noqa: E402
from tools.eval_heldout_suite import (  # noqa: E402
    DEFAULT_PROMPT_NORM_ZERO_SHOT,
    load_peft_or_s1_checkpoint,
    resolve_uniflow_checkpoint,
)
from tools.precompute_clean_bases import SourceZipImageStore  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Deterministic Query Deduplication, Filenames & Sharding
# ---------------------------------------------------------------------------


def resolve_query_key(rec: Mapping[str, Any]) -> str:
    """Return canonical query-image dedup key shared across all task views/modes of the same query."""
    src = str(rec.get("source") or "").strip()
    cat = str(rec.get("category") or "").strip()
    img_path = str(rec.get("image_path") or "").strip()
    img_member = str(rec.get("image_member") or "").strip()
    if img_path:
        return f"{src}::{cat}::path::{img_path}"
    if img_member:
        return f"{src}::{cat}::member::{img_member}"
    fallback_id = str(rec.get("parent_id") or rec.get("id") or rec.get("episode_id") or "").strip()
    if not fallback_id:
        raise ValueError(f"Record missing image_path, image_member, and id: {dict(rec)}")
    return f"{src}::{cat}::id::{fallback_id}"


def blind_repair_filename(resolved_query_key: str) -> str:
    """Deterministic collision-resistant PNG filename `sha1(resolved_query_key)[:16].png`."""
    digest = hashlib.sha1(resolved_query_key.encode("utf-8")).hexdigest()[:16]
    return f"{digest}.png"


def blind_repair_path_for_record(rec: Mapping[str, Any], out_dir: Path) -> Path:
    return Path(out_dir) / blind_repair_filename(resolve_query_key(rec))


def _record_ref_count(rec: Mapping[str, Any]) -> int:
    if rec.get("has_reference") is False:
        return 0
    rp_list = rec.get("ref_image_paths")
    if isinstance(rp_list, (list, tuple)) and rp_list:
        return sum(1 for x in rp_list if x)
    rm_list = rec.get("ref_members")
    if isinstance(rm_list, (list, tuple)) and rm_list:
        return sum(1 for x in rm_list if x)
    if rec.get("ref_path") or rec.get("ref_member"):
        return 1
    return 0


def load_and_audit_jsonl(input_jsonl: Path) -> list[dict[str, Any]]:
    """Read all records from `input_jsonl`, hard-enforcing `assert_source_only_record()` on EVERY row."""
    p = Path(input_jsonl)
    if not p.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {p}")
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for row_idx, raw_line in enumerate(fh):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            assert_source_only_record(rec, context=f"{p.name}:row={row_idx}")
            records.append(rec)
    return records


def collect_unique_query_jobs(
    records: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    max_refs: int = 4,
) -> list[dict[str, Any]]:
    """Audit all records and build deterministically sorted unique-query blind-repair jobs.

    STRICTLY strips all GT labels / masks / defect descriptions from the job payload so the
    repair generator cannot accidentally access any privileged ground-truth signal.
    """
    by_key: dict[str, dict[str, Any]] = {}
    for row_idx, rec in enumerate(records):
        assert_source_only_record(rec, context=f"collect_jobs:row={row_idx}")
        q_key = resolve_query_key(rec)
        ref_cnt = _record_ref_count(rec)
        prev = by_key.get(q_key)
        if prev is not None and ref_cnt <= prev["_ref_cnt"]:
            prev["num_records"] += 1
            continue

        # Copy ONLY non-privileged query & reference image locators (0 GT mask/label fields!)
        has_ref = rec.get("has_reference") is not False
        ref_paths: list[str] = []
        ref_members: list[str] = []
        if has_ref:
            raw_rps = rec.get("ref_image_paths")
            if isinstance(raw_rps, (list, tuple)) and raw_rps:
                ref_paths = [str(x) for x in raw_rps if x][: max(0, int(max_refs))]
            elif rec.get("ref_path"):
                ref_paths = [str(rec["ref_path"])]
            raw_rms = rec.get("ref_members")
            if isinstance(raw_rms, (list, tuple)) and raw_rms:
                ref_members = [str(x) for x in raw_rms if x][: max(0, int(max_refs))]
            elif rec.get("ref_member"):
                ref_members = [str(rec["ref_member"])]

        n_prev = prev["num_records"] + 1 if prev is not None else 1
        by_key[q_key] = {
            "query_key": q_key,
            "filename": blind_repair_filename(q_key),
            "out_path": Path(out_dir) / blind_repair_filename(q_key),
            "source": str(rec.get("source") or ""),
            "category": str(rec.get("category") or ""),
            "image_path": str(rec["image_path"]) if rec.get("image_path") else None,
            "image_member": str(rec["image_member"]) if rec.get("image_member") else None,
            "ref_paths": ref_paths,
            "ref_members": ref_members,
            "_ref_cnt": ref_cnt,
            "num_records": n_prev,
        }

    return [by_key[k] for k in sorted(by_key.keys())]


def slice_jobs_for_shard(
    jobs: Sequence[dict[str, Any]],
    shard_idx: int,
    num_shards: int,
) -> list[dict[str, Any]]:
    """Deterministic complete round-robin partition across `num_shards` (0 overlap, 0 drops)."""
    if int(num_shards) < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= int(shard_idx) < int(num_shards)):
        raise ValueError(f"shard_idx must be in [0, {num_shards}), got {shard_idx}")
    return [job for i, job in enumerate(jobs) if (i % int(num_shards)) == int(shard_idx)]


def derive_sample_seed(base_seed: int, query_key: str) -> int:
    """Shard-invariant deterministic seed derived solely from `(base_seed, query_key)`."""
    h = int(hashlib.sha1(query_key.encode("utf-8")).hexdigest()[:8], 16)
    return int((int(base_seed) + h) & 0x7FFFFFFF)


# ---------------------------------------------------------------------------
# 2. Zero-Leakage Blind Repair Execution (1-Step `x0_hat` OR N-Step Blind ODE)
# ---------------------------------------------------------------------------


def _norm_tensor_to_pil(x_norm: torch.Tensor) -> Image.Image:
    arr = (
        (x_norm.detach().float() * 0.5 + 0.5)
        .clamp(0.0, 1.0)[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        * 255.0
    ).round().astype(np.uint8)
    return Image.fromarray(arr)


def select_blind_repair_prompt(ref_imgs: Sequence[Image.Image]) -> str:
    """Return fixed zero-leakage blind repair prompt matching Pillar 1 evaluation."""
    return DEFAULT_PROMPT_NORM if len(ref_imgs) > 0 else DEFAULT_PROMPT_NORM_ZERO_SHOT


@torch.no_grad()
def run_blind_repair_image(
    adapter: Any,
    query_img: Image.Image,
    ref_imgs: Sequence[Image.Image],
    *,
    ode_steps: int = 4,
    cfg_scale: float = 3.0,
    target_pixels: int = 512 * 512,
    seed: int = 0,
    same_weight_keep: bool = True,
    t_single: float = 0.45,
) -> Image.Image:
    """Run strictly blind counterfactual self-repair (0 GT mask, 0 defect-type prompt).

    - `ode_steps == 1`: single-step `fast_cgf` blind repair endpoint `x0_hat` (`y0_norm_mean`)
      at `t = t_single` (default `0.45`), 100% physically aligned with Pillar 1 CGF inference.
    - `ode_steps >= 2`: unclamped blind `ode_steps`-step Euler ODE via `sample_zero_drift_pil`
      with `unclamped=True` and all-ones mask (never touches any GT mask!).
    """
    steps = int(ode_steps)
    if steps < 1:
        raise ValueError(f"ode_steps must be >= 1, got {ode_steps}")

    refs = list(ref_imgs)
    blind_prompt = select_blind_repair_prompt(refs)
    swk = bool(same_weight_keep)

    if steps == 1:
        cgf_out = compute_cgf_batched(
            adapter=adapter,
            query_img=query_img,
            ref_imgs=refs,
            prompt_norm=blind_prompt,
            t_grid_sn=(float(t_single),),
            num_noise=1,
            init_mode="interpolated",
            target_pixels=int(target_pixels),
            seed=int(seed),
            disable_adapter_for_null=not swk,
            same_weight_keep=swk,
            null_drop_refs=swk,
        )
        return _norm_tensor_to_pil(cgf_out.y0_norm_mean)

    ones_mask = torch.ones((1, 1, 1, 1), device=getattr(adapter, "device", "cpu"), dtype=torch.float32)
    return adapter.sample_zero_drift_pil(
        query_img=query_img,
        ref_imgs=refs,
        support_mask=ones_mask,
        prompt=blind_prompt,
        num_steps=steps,
        cfg_scale=float(cfg_scale),
        target_pixels=int(target_pixels),
        seed=int(seed),
        disable_adapter_for_null=not swk,
        unclamped=True,
        feather_px=0,
        same_weight_keep=swk,
        null_drop_refs=swk,
    )


def _atomic_save_png(img: Image.Image, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.{os.getpid()}.png")
    img.convert("RGB").save(tmp_path, format="PNG")
    os.replace(tmp_path, out_path)


def _load_job_images(
    job: Mapping[str, Any],
    store: SourceZipImageStore,
) -> tuple[Image.Image, list[Image.Image]]:
    cat = job.get("category")
    src = job.get("source")
    q_img = store.read_rgb(job.get("image_path"), job.get("image_member"), cat, src)

    ref_imgs: list[Image.Image] = []
    ref_paths = job.get("ref_paths") or []
    ref_members = job.get("ref_members") or []
    if ref_paths:
        for rp in ref_paths:
            im = store.read_rgb_optional(rp, None, cat, src)
            if im is not None:
                ref_imgs.append(im)
    elif ref_members:
        for rm in ref_members:
            im = store.read_rgb_optional(None, rm, cat, src)
            if im is not None:
                ref_imgs.append(im)
    return q_img, ref_imgs


def execute_blind_repair_jobs(
    jobs: Sequence[dict[str, Any]],
    *,
    store: SourceZipImageStore,
    repair_fn: Callable[[Image.Image, list[Image.Image], int], Image.Image],
    base_seed: int = 42,
    overwrite: bool = False,
    log_every: int = 25,
) -> dict[str, Any]:
    """Run blind repair over a shard's unique-query jobs with crash-safe resume & atomic PNG saves."""
    t0 = time.time()
    total = len(jobs)
    generated = 0
    skipped_existing = 0

    for idx, job in enumerate(jobs):
        out_path: Path = Path(job["out_path"])
        if (not overwrite) and out_path.is_file() and out_path.stat().st_size > 0:
            skipped_existing += 1
            continue

        q_img, ref_imgs = _load_job_images(job, store)
        sample_seed = derive_sample_seed(base_seed, str(job["query_key"]))
        rep_img = repair_fn(q_img, ref_imgs, sample_seed)
        _atomic_save_png(rep_img, out_path)
        generated += 1

        if log_every > 0 and ((idx + 1) % int(log_every) == 0 or (idx + 1) == total):
            dt = time.time() - t0
            rate = generated / max(dt, 1e-6)
            print(
                f"[precompute_v3_blind_repair] {idx + 1}/{total} "
                f"(generated={generated}, skipped={skipped_existing}, {rate:.2f} gen/s, {dt:.1f}s)",
                flush=True,
            )

    return {
        "shard_jobs": total,
        "generated": generated,
        "skipped_existing": skipped_existing,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3. Backfill `--out-jsonl` & `--merge-only` Verification
# ---------------------------------------------------------------------------


def backfill_blind_repair_jsonl(
    input_jsonl: Path,
    out_dir: Path,
    out_jsonl: Path,
    *,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Audit all rows and atomically write `out_jsonl` with `blind_repair_path` populated."""
    records = load_and_audit_jsonl(input_jsonl)
    out_dir_resolved = Path(out_dir).resolve()

    filled_rows: list[dict[str, Any]] = []
    missing_keys: set[str] = set()
    unique_keys: set[str] = set()
    filled_count = 0

    for rec in records:
        q_key = resolve_query_key(rec)
        unique_keys.add(q_key)
        png_path = out_dir_resolved / blind_repair_filename(q_key)
        row = dict(rec)
        if png_path.is_file() and png_path.stat().st_size > 0:
            row["blind_repair_path"] = str(png_path)
            filled_count += 1
        else:
            missing_keys.add(q_key)
            row["blind_repair_path"] = None
        filled_rows.append(row)

    if missing_keys and not allow_missing:
        sample_missing = sorted(missing_keys)[:5]
        raise FileNotFoundError(
            f"Missing {len(missing_keys)}/{len(unique_keys)} blind repair PNGs in {out_dir_resolved} "
            f"(examples: {sample_missing}). Finish all shards first or pass --allow-missing."
        )

    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f"{out_p.name}.tmp.{os.getpid()}")
    with tmp_p.open("w", encoding="utf-8") as fh:
        for row in filled_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_p, out_p)

    return {
        "input_jsonl": str(input_jsonl),
        "out_dir": str(out_dir_resolved),
        "out_jsonl": str(out_p),
        "total_records": len(filled_rows),
        "unique_queries": len(unique_keys),
        "filled_records": filled_count,
        "missing_unique_queries": len(missing_keys),
        "coverage_pct": round(100.0 * filled_count / max(1, len(filled_rows)), 2),
    }


# ---------------------------------------------------------------------------
# 4. CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-jsonl", type=Path, required=True, help="Source-only v3 JSONL (e.g. uniflow_v3_sft_train.jsonl)")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for deduplicated blind repair PNGs")
    p.add_argument("--out-jsonl", type=Path, default=None, help="Output JSONL with `blind_repair_path` backfilled")
    p.add_argument(
        "--merge-only",
        action="store_true",
        default=False,
        help="Skip GPU generation; verify PNG coverage in --out-dir and backfill --out-jsonl on CPU",
    )
    p.add_argument(
        "--allow-missing",
        action="store_true",
        default=False,
        help="Allow --merge-only / backfill to succeed with missing PNGs recorded as null (default raises)",
    )

    # Model / checkpoint options (required unless --merge-only)
    p.add_argument("--model-dir", type=Path, default=None, help="SenseNova-U1.5-8B-MoT base directory")
    p.add_argument("--sensenova-repo", type=Path, default=None, help="OpenSenseNova/SenseNova-U1 repo directory")
    p.add_argument("--peft-adapter", type=Path, default=None, help="Pure K=1 PEFT export or parent ckpt_step_* dir")
    p.add_argument("--ckpt-dir", type=Path, default=None, help="Optional checkpoint dir fallback")
    p.add_argument("--merge-peft", action="store_true", default=False, help="Permanently merge PEFT LoRA into base weights")
    p.add_argument(
        "--same-weight-keep",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use same-weight keep prompt branch without adapter switching (default True)",
    )
    p.add_argument("--allow-untrained-base", action="store_true", default=False)

    # Blind repair generation settings
    p.add_argument(
        "--ode-steps",
        type=int,
        default=4,
        help="Blind repair steps: 1 = 1-step fast_cgf x0_hat endpoint (fastest, Pillar 1 aligned); >=2 = unclamped blind Euler ODE (default 4)",
    )
    p.add_argument("--t-single", type=float, default=0.45, help="Timestep t for --ode-steps 1 (default 0.45)")
    p.add_argument("--cfg-scale", type=float, default=3.0, help="CFG scale for --ode-steps >= 2 (default 3.0)")
    p.add_argument("--target-pixels", type=int, default=512 * 512)
    p.add_argument("--max-refs", type=int, default=4, help="Max sample reference images passed to blind repair (default 4)")
    p.add_argument("--seed", type=int, default=42)

    # Data roots & multi-GPU sharding
    p.add_argument("--realiad-root", type=Path, default=DEFAULT_REALIAD_ROOT)
    p.add_argument("--variety-root", type=Path, default=DEFAULT_VARIETY_ROOT)
    p.add_argument("--image-root", type=Path, default=None)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--overwrite", action="store_true", default=False)
    p.add_argument("--log-every", type=int, default=25)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Pure CPU merge/backfill mode (no GPU / no model weights loaded)
    if args.merge_only:
        if args.out_jsonl is None:
            raise SystemExit("--out-jsonl is required when using --merge-only.")
        summary = backfill_blind_repair_jsonl(
            args.input_jsonl,
            args.out_dir,
            args.out_jsonl,
            allow_missing=bool(args.allow_missing),
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return 0

    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise SystemExit(f"Invalid sharding: shard_idx={args.shard_idx}, num_shards={args.num_shards}")

    # Hard source-only audit BEFORE loading any 8B model weights!
    records = load_and_audit_jsonl(args.input_jsonl)
    all_jobs = collect_unique_query_jobs(records, args.out_dir, max_refs=args.max_refs)
    shard_jobs = slice_jobs_for_shard(all_jobs, shard_idx=args.shard_idx, num_shards=args.num_shards)

    if args.model_dir is None or args.sensenova_repo is None:
        raise SystemExit("--model-dir and --sensenova-repo are required unless --merge-only is set.")
    resolve_uniflow_checkpoint(
        ckpt_dir=args.ckpt_dir,
        peft_adapter=args.peft_adapter,
        allow_untrained_base=bool(args.allow_untrained_base),
    )

    from iadu.fixpoint.sensenova_adapter import SenseNovaFixpointAdapter, patch_und_sdpa_attention

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    adapter = SenseNovaFixpointAdapter(args.model_dir, args.sensenova_repo, device=device, dtype=dtype)
    _, load_meta = load_peft_or_s1_checkpoint(
        adapter,
        args.ckpt_dir,
        device,
        peft_adapter=args.peft_adapter,
        merge_peft=bool(args.merge_peft),
        allow_untrained_base=bool(args.allow_untrained_base),
    )
    if getattr(adapter, "model", None) is not None:
        patch_und_sdpa_attention(adapter.model)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with SourceZipImageStore(
        realiad_root=args.realiad_root,
        variety_root=args.variety_root,
        image_root=args.image_root,
    ) as store:
        shard_stats = execute_blind_repair_jobs(
            shard_jobs,
            store=store,
            repair_fn=lambda q_im, r_ims, s_seed: run_blind_repair_image(
                adapter,
                q_im,
                r_ims,
                ode_steps=args.ode_steps,
                cfg_scale=args.cfg_scale,
                target_pixels=args.target_pixels,
                seed=s_seed,
                same_weight_keep=bool(args.same_weight_keep),
                t_single=float(args.t_single),
            ),
            base_seed=int(args.seed),
            overwrite=bool(args.overwrite),
            log_every=int(args.log_every),
        )

    out_summary: dict[str, Any] = {
        "shard_idx": int(args.shard_idx),
        "num_shards": int(args.num_shards),
        "total_records": len(records),
        "total_unique_queries": len(all_jobs),
        "ode_steps": int(args.ode_steps),
        "merge_peft": bool(args.merge_peft),
        "same_weight_keep": bool(args.same_weight_keep),
        "load_meta": load_meta,
        **shard_stats,
    }
    if args.num_shards == 1 and args.out_jsonl is not None:
        out_summary["backfill"] = backfill_blind_repair_jsonl(
            args.input_jsonl,
            args.out_dir,
            args.out_jsonl,
            allow_missing=bool(args.allow_missing),
        )
    print(json.dumps(out_summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
