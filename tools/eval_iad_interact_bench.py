#!/usr/bin/env python3
"""End-to-End 8-GPU Parallel Evaluator for `IAD-InteractBench` (Zero Preset `task_type` Flags).

Evaluates SenseNova-U1.5-8B-MoT (Base or Pure K=1 `--peft-adapter --merge-peft --same-weight-keep`
with optional `MoT-Bridge`, in Thinking or `--disable-thinking` Non-Thinking mode) on multi-turn
interactive inspection, localization, adversarial refusal, targeted repair, and controllable
defect synthesis WITHOUT exposing any `workflow`, `task_type`, or `expected_action` flag to the model.

When the model autonomously emits a SenseNova native-`<img>` (token ID `151670`) action trigger
(`[ACTION: REPAIR | ...]\n<img>` or `[ACTION: INJECT | ...]\n<img>`), this evaluator runs the
EXACT SAME merged single-weight model's `sample_zero_drift_pil` / `sample_inject_pil`
(`feather_px=4`, `same_weight_keep=True`) to synthesize the edited image, saves it to disk, and
delegates final deterministic scoring to `tools.build_iad_interact_bench.evaluate_interact_bench_predictions`.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from iadu.eval.open_bench import (
    assert_heldout_allowed,
    extract_bboxes,
    strip_think_tags,
)
from iadu.fixpoint.train_s2_ddp import DEFAULT_INJECT_PROMPT_TPL
from iadu.fixpoint.train_und_lora import PROMPT_NORM, UND_SYSTEM_PROMPT
from tools.build_iad_interact_bench import (
    _boxes_to_bool_mask,
    evaluate_interact_bench_predictions,
)
from tools.eval_mmad_open import (
    NON_THINKING_ASSISTANT_PREFIX,
    SenseNovaOpenEvaluator,
)
from tools.synth_privileged_deep_groundiad import (
    SENSENOVA_NATIVE_IMG_TOKEN,
    SENSENOVA_NATIVE_IMG_TOKEN_ID,
    parse_action_tags,
)

DEFAULT_MODEL_DIR = Path("models/sensenova/SenseNova-U1.5-8B-MoT")
DEFAULT_SENSENOVA_REPO = Path("models/ref_code/SenseNova-U1")
DEFAULT_BENCH_JSONL = Path("benchmarks/iad_interact_bench_600.jsonl")

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SPECIAL_STRIP_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")


def _safe_filename(episode_id: str) -> str:
    return _SAFE_ID_RE.sub("_", episode_id).strip("_") or "episode"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _decode_preserving_native_img(tokenizer: Any, gen_ids: torch.Tensor, turn_sep: str) -> tuple[str, bool]:
    """Decode generated token IDs while STRICTLY preserving SenseNova native `<img>` (151670)."""
    id_list = gen_ids.tolist() if hasattr(gen_ids, "tolist") else [int(x) for x in gen_ids]
    img_id = int(tokenizer.convert_tokens_to_ids(SENSENOVA_NATIVE_IMG_TOKEN))
    if img_id < 0:
        img_id = SENSENOVA_NATIVE_IMG_TOKEN_ID
    has_img_id = img_id in id_list

    raw_text = tokenizer.decode(id_list, skip_special_tokens=False)
    sep = (turn_sep or "<|im_end|>").strip()
    if sep:
        raw_text = raw_text.split(sep)[0]
    for tok_s in _SPECIAL_STRIP_TOKENS:
        if tok_s in raw_text:
            raw_text = raw_text.split(tok_s)[0]
    # Remove any accidental `<IMG_CONTEXT>` / `</img>` while preserving `<img>` & `<think>...</think>`
    raw_text = raw_text.replace("<IMG_CONTEXT>", "")
    return raw_text.strip(), has_img_id


@torch.no_grad()
def generate_multiturn_turn(
    evaluator: SenseNovaOpenEvaluator,
    images: Sequence[Image.Image],
    history: Sequence[tuple[str, str]],
    user_turn: str,
    *,
    max_new_tokens: int = 512,
    min_pixels: int = 384 * 384,
    max_pixels: int = 768 * 768,
    system_message: str = UND_SYSTEM_PROMPT,
    disable_thinking: bool = False,
    field: torch.Tensor | None = None,
    delta_h_gen: torch.Tensor | None = None,
    query_img_index: int = 1,
    cached_vision: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Run one turn of multi-turn greedy decoding with cached vision/MoT-Bridge embeddings.

    Strictly preserves SenseNova native `<img>` (token ID `151670`) in decoded text so
    `parse_action_tags(..., require_native_img=True)` detects autonomous generation triggers.
    """
    from sensenova_u1.models.neo_unify.conversation import get_conv_template
    from sensenova_u1.models.neo_unify.modeling_neo_chat import load_image_native

    m = evaluator.adapter.model
    tok = evaluator.adapter.tokenizer
    und_adapter = "und" if evaluator.has_und_lora else None

    IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN = "<img>", "</img>", "<IMG_CONTEXT>"
    img_ctx_id = int(tok.convert_tokens_to_ids(IMG_CONTEXT_TOKEN))
    img_start_id = int(tok.convert_tokens_to_ids(IMG_START_TOKEN))
    m.img_context_token_id = img_ctx_id
    m.img_start_token_id = img_start_id

    # Compute pixel_values / grid_hw / MoT-Bridge visual_features ONCE per episode and reuse across turns
    if cached_vision is None:
        pvs, ghws = [], []
        per_img_max = min(max_pixels, (2048 * 2048) // max(1, len(images)))
        per_img_min = min(min_pixels, per_img_max)
        for img in images:
            pv, ghw = load_image_native(
                img.convert("RGB"),
                m.patch_size,
                m.downsample_ratio,
                min_pixels=per_img_min,
                max_pixels=per_img_max,
                upscale=False,
            )
            pvs.append(pv.to(device=evaluator.device, dtype=evaluator.dtype))
            ghws.append(ghw.to(device=evaluator.device))
        pixel_values = torch.cat(pvs, dim=0)
        grid_hw = torch.cat(ghws, dim=0)

        raw_visual_features: torch.Tensor | None = None
        visual_features: torch.Tensor | None = None
        if hasattr(m, "extract_feature") and callable(m.extract_feature):
            # Extract raw visual features ONCE on the exact ordered image group batch BEFORE MoT-Bridge,
            # enabling identical cross-turn caching on BOTH bridge and zero-sidecar (no-bridge) paths!
            raw_visual_features = m.extract_feature(pixel_values, grid_hw=grid_hw)
        mot_bridge = getattr(evaluator, "mot_bridge", None)
        if mot_bridge is not None and field is not None and raw_visual_features is not None:
            visual_features, _ = mot_bridge.inject_into_vit_embeds(
                vit_embeds=raw_visual_features,
                grid_hw=grid_hw,
                query_img_index=int(query_img_index),
                field=field,
                delta_h_gen=delta_h_gen,
                downsample_ratio=float(m.downsample_ratio),
                intervention_mode="aligned",
            )
        else:
            visual_features = raw_visual_features
        cached_vision = {
            "pixel_values": pixel_values,
            "grid_hw": grid_hw,
            "raw_visual_features": raw_visual_features,
            "visual_features": visual_features,
        }

    pixel_values = cached_vision["pixel_values"]
    grid_hw = cached_vision["grid_hw"]
    visual_features = cached_vision["visual_features"]

    template = get_conv_template(m.template)
    template.system_message = system_message
    for prev_u, prev_a in history:
        template.append_message(template.roles[0], prev_u)
        template.append_message(template.roles[1], prev_a)
    template.append_message(template.roles[0], user_turn)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    if disable_thinking:
        query = query + NON_THINKING_ASSISTANT_PREFIX
    eos_token_id = int(tok.convert_tokens_to_ids(template.sep.strip()))

    for i in range(grid_hw.shape[0]):
        n_tok = int(grid_hw[i, 0] * grid_hw[i, 1] * (m.downsample_ratio ** 2))
        img_toks = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * n_tok + IMG_END_TOKEN
        query = query.replace("<image>", img_toks, 1)

    input_ids = tok(query, return_tensors="pt")["input_ids"].to(evaluator.device)

    # Forbid `<IMG_CONTEXT>` only; NEVER forbid `<img>` (151670) so native generation trigger works!
    forbid_ids = [img_ctx_id] if img_ctx_id >= 0 else None

    with evaluator._adapter_scope(und_adapter):
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "grid_hw": grid_hw,
            "eos_token_id": eos_token_id,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "num_return_sequences": 1,
            "forbid_token_ids": forbid_ids,
        }
        if visual_features is not None:
            gen_kwargs["visual_features"] = visual_features
        else:
            gen_kwargs["pixel_values"] = pixel_values
        gen_ids = evaluator.adapter.generate_und_ids(**gen_kwargs)[0]

    gen_list = gen_ids.tolist() if hasattr(gen_ids, "tolist") else list(gen_ids)
    n_out = len(gen_list)
    eos_set = {eos_token_id}
    if getattr(tok, "eos_token_id", None) is not None:
        eos_set.add(int(tok.eos_token_id))
    ended_with_eos = bool(gen_list and int(gen_list[-1]) in eos_set)
    truncated = bool(n_out >= int(max_new_tokens) and not ended_with_eos)

    text, has_img_id = _decode_preserving_native_img(tok, gen_ids, template.sep)
    meta = {
        "output_tokens": int(n_out),
        "max_new_tokens": int(max_new_tokens),
        "truncated": truncated,
        "finish_reason": "length" if truncated else "stop",
        "has_native_img_token_id": bool(has_img_id),
    }
    return text, meta, cached_vision


def _compute_routing_f1_metrics(routing_confusion: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    """Derive BAGEL-compatible `routing_macro_f1`, `routing_f1_by_action`, and `routing_acc_by_action`."""
    actions = ("NONE", "REPAIR", "INJECT")
    f1_by_act: dict[str, float] = {}
    acc_by_act: dict[str, float] = {}
    for act in actions:
        tp = int(routing_confusion.get(act, {}).get(act, 0))
        gt_tot = sum(int(v) for v in routing_confusion.get(act, {}).values())
        pred_tot = sum(int(row.get(act, 0)) for row in routing_confusion.values())
        prec = tp / pred_tot if pred_tot > 0 else 0.0
        rec = tp / gt_tot if gt_tot > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_by_act[act] = round(f1, 4)
        acc_by_act[act] = round(rec, 4)
    macro_f1 = round(sum(f1_by_act.values()) / len(actions), 4)
    return {
        "routing_macro_f1": macro_f1,
        "routing_f1_by_action": f1_by_act,
        "routing_acc_by_action": acc_by_act,
    }


def run_shard(args: argparse.Namespace, evaluator_override: Any | None = None) -> None:
    assert_heldout_allowed(
        [args.bench_jsonl],
        allow_heldout_final=args.allow_heldout_final,
        context="eval_iad_interact_bench",
    )
    if evaluator_override is None:
        if args.base_only and args.peft_adapter is not None:
            raise ValueError("Cannot pass both --base-only and --peft-adapter.")
        if not args.base_only and args.peft_adapter is None:
            raise ValueError("Specify either --base-only or --peft-adapter <dir>.")

    bench_episodes = _load_jsonl(args.bench_jsonl)
    shard_items = [
        (idx, ep)
        for idx, ep in enumerate(bench_episodes)
        if (idx % args.num_shards) == args.shard_idx
    ]
    print(
        f"[InteractBench shard {args.shard_idx}/{args.num_shards}] "
        f"episodes={len(shard_items)}/{len(bench_episodes)} "
        f"base_only={args.base_only} disable_thinking={args.disable_thinking}",
        flush=True,
    )

    t_load = time.time()
    eff_bridge = None if args.base_only else (None if str(args.mot_bridge_ckpt).lower() == "none" else args.mot_bridge_ckpt)
    eff_swk: bool | None = True if args.same_weight_keep else (False if args.no_same_weight_keep else None)
    if evaluator_override is not None:
        evaluator = evaluator_override
    else:
        evaluator = SenseNovaOpenEvaluator(
            model_dir=args.model_dir,
            sensenova_repo=args.sensenova_repo,
            peft_adapter=None if args.base_only else args.peft_adapter,
            merge_peft=bool(args.merge_peft and not args.base_only),
            same_weight_keep=eff_swk,
            mot_bridge_ckpt=eff_bridge,
            device="cuda",
            dtype=torch.bfloat16,
            disable_thinking=bool(args.disable_thinking),
        )
    use_swk = bool(getattr(evaluator, "same_weight_keep", True)) if not args.base_only else True
    has_bridge = getattr(evaluator, "mot_bridge", None) is not None
    use_native_self_repair = bool(getattr(args, "use_native_self_repair_slot", False))
    blind_repair_steps = max(1, int(getattr(args, "blind_repair_steps", 1)))
    if use_native_self_repair:
        from iadu.fixpoint.train_uniflow_ddp import insert_native_self_repair_placeholder
        from tools.precompute_v3_blind_repair import run_blind_repair_image
    print(
        f"[InteractBench shard {args.shard_idx}] Loaded model in {time.time()-t_load:.1f}s "
        f"load_meta={json.dumps(getattr(evaluator, 'load_meta', {}))}",
        flush=True,
    )

    max_new_tokens = int(args.max_new_tokens) if args.max_new_tokens is not None else (512 if args.disable_thinking else 1024)

    gen_img_dir = Path(args.gen_img_dir) if args.gen_img_dir is not None else (args.out.parent / "gen_imgs")
    gen_img_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    zip_cache: dict[str, zipfile.ZipFile] = {}

    def _read_img(spec: Mapping[str, Any]) -> Image.Image:
        zp = str(spec["zip_path"])
        if zp not in zip_cache:
            zip_cache[zp] = zipfile.ZipFile(zp, "r")
        with Image.open(io.BytesIO(zip_cache[zp].read(str(spec["member"])))) as im:
            return im.convert("RGB")

    t0 = time.time()
    n_gen_repair = 0
    n_gen_inject = 0
    out_rows: list[dict[str, Any]] = []

    try:
        for local_i, (global_idx, ep) in enumerate(shard_items):
            ep_t0 = time.time()
            ep_id = str(ep["episode_id"])
            # STRICT ZERO TASK-TYPE LEAKAGE: read ONLY `model_input`!
            model_in = ep["model_input"]
            img_specs = model_in["images"]
            user_turns: list[str] = list(model_in["user_turns"])
            ref_img = _read_img(img_specs[0])
            query_img = _read_img(img_specs[1])
            base_images = [ref_img, query_img]
            if use_native_self_repair:
                if hasattr(evaluator, "generate_blind_self_repair") and callable(evaluator.generate_blind_self_repair):
                    rep_pil = evaluator.generate_blind_self_repair(
                        query_img=query_img,
                        ref_imgs=[ref_img],
                        ode_steps=blind_repair_steps,
                        target_pixels=int(args.target_pixels),
                        seed=int(args.seed),
                        cfg_scale=float(args.repair_cfg_scale),
                        same_weight_keep=use_swk,
                    )
                else:
                    rep_pil = run_blind_repair_image(
                        evaluator.adapter,
                        query_img=query_img,
                        ref_imgs=[ref_img],
                        ode_steps=blind_repair_steps,
                        cfg_scale=float(args.repair_cfg_scale),
                        target_pixels=int(args.target_pixels),
                        seed=int(args.seed),
                        same_weight_keep=use_swk,
                    )
                images = [ref_img, query_img, rep_pil]
                if user_turns:
                    user_turns[0] = insert_native_self_repair_placeholder(
                        user_turns[0], num_base_images=len(base_images)
                    )
            else:
                images = list(base_images)

            field = None
            small_map = None
            delta_h_gen = None
            if has_bridge:
                field, small_map, delta_h_gen = evaluator.compute_physical_field(
                    query_img=query_img,
                    ref_imgs=[ref_img],
                    target_pixels=int(args.target_pixels),
                    seed=int(args.seed),
                )

            history: list[tuple[str, str]] = []
            assistant_turns: list[str] = []
            turn_metas: list[dict[str, Any]] = []
            cached_vision: dict[str, Any] | None = None

            for ut in user_turns:
                resp_text, t_meta, cached_vision = generate_multiturn_turn(
                    evaluator=evaluator,
                    images=images,
                    history=history,
                    user_turn=ut,
                    max_new_tokens=max_new_tokens,
                    system_message=UND_SYSTEM_PROMPT,
                    disable_thinking=bool(args.disable_thinking),
                    field=field,
                    delta_h_gen=delta_h_gen,
                    query_img_index=1,
                    cached_vision=cached_vision,
                )
                assistant_turns.append(resp_text)
                turn_metas.append(t_meta)
                hist_resp = (
                    (NON_THINKING_ASSISTANT_PREFIX + resp_text)
                    if (args.disable_thinking and not resp_text.lstrip().startswith("<think>"))
                    else resp_text
                )
                history.append((ut, hist_resp))

            # Check autonomous native-`<img>` action trigger on final turn
            final_text = assistant_turns[-1] if assistant_turns else ""
            final_tags = parse_action_tags(final_text, require_native_img=True)
            actions_found = list(dict.fromkeys(tg.action for tg in final_tags))
            if not actions_found:
                pred_action = "NONE"
            elif len(actions_found) == 1:
                pred_action = actions_found[0]
            else:
                pred_action = "AMBIGUOUS"

            gen_img_path_str: str | None = None
            gen_error: str | None = None
            if not args.skip_image_gen and pred_action in ("REPAIR", "INJECT"):
                matched = [tg for tg in final_tags if tg.action == pred_action]
                pred_boxes = [list(b) for tg in matched for b in tg.target_boxes_norm]
                if not pred_boxes and assistant_turns:
                    # Fallback to Turn-1 predicted BBox (still strictly model-predicted, zero GT!)
                    pred_boxes = extract_bboxes(
                        strip_think_tags(assistant_turns[0]),
                        image_width=query_img.width,
                        image_height=query_img.height,
                    )

                if pred_boxes:
                    edit_mask_bool = _boxes_to_bool_mask(pred_boxes, query_img.height, query_img.width)
                elif pred_action == "REPAIR" and small_map is not None:
                    # Fallback for REPAIR if model omitted bbox coordinates: Stage-1 physical hotspot
                    m_pil = Image.fromarray(((small_map >= 0.22).astype(np.uint8) * 255)).resize(
                        (query_img.width, query_img.height), Image.NEAREST
                    )
                    edit_mask_bool = np.asarray(m_pil) > 127
                else:
                    edit_mask_bool = np.zeros((query_img.height, query_img.width), dtype=bool)

                if edit_mask_bool.any():
                    try:
                        if pred_action == "REPAIR":
                            supp_t = torch.from_numpy(edit_mask_bool.astype(np.float32))[None, None].to(evaluator.device)
                            out_pil = evaluator.adapter.sample_zero_drift_pil(
                                query_img=query_img,
                                ref_imgs=[ref_img],
                                support_mask=supp_t,
                                prompt=PROMPT_NORM,
                                num_steps=int(args.ode_steps),
                                cfg_scale=float(args.repair_cfg_scale),
                                target_pixels=int(args.target_pixels),
                                seed=int(args.seed),
                                disable_adapter_for_null=not use_swk,
                                unclamped=False,
                                feather_px=int(args.feather_px),
                                same_weight_keep=use_swk,
                            )
                            n_gen_repair += 1
                        else:
                            raw_desc = next((tg.instruction for tg in matched if tg.instruction), "").strip()
                            cat_txt = str(ep.get("category", "part")).replace("_", " ")
                            inj_prompt = DEFAULT_INJECT_PROMPT_TPL.format(
                                defect_desc=raw_desc or "surface defect",
                                category=cat_txt,
                            )
                            out_pil = evaluator.adapter.sample_inject_pil(
                                normal_img=query_img,
                                mask_np=edit_mask_bool.astype(np.float32),
                                prompt=inj_prompt,
                                num_steps=int(args.ode_steps),
                                cfg_scale=float(args.inject_cfg_scale),
                                target_pixels=int(args.target_pixels),
                                seed=int(args.seed),
                                unclamped=False,
                                feather_px=int(args.feather_px),
                                same_weight_keep=use_swk,
                            )
                            n_gen_inject += 1

                        if out_pil.size != query_img.size:
                            out_pil = out_pil.resize(query_img.size, Image.LANCZOS)
                        out_img_path = gen_img_dir / f"{global_idx:04d}_{_safe_filename(ep_id)}.png"
                        out_pil.save(out_img_path)
                        gen_img_path_str = str(out_img_path)
                    except Exception as exc:
                        gen_error = f"{type(exc).__name__}: {exc}"

            rec: dict[str, Any] = {
                "_idx": int(global_idx),
                "episode_id": ep_id,
                "dataset": ep["dataset"],
                "category": ep["category"],
                "assistant_turns": assistant_turns,
                "predicted_action": pred_action,
                "parsed_action_tags": [tg.to_dict() for tg in final_tags],
                "generated_image_path": gen_img_path_str,
                "turn_meta": turn_metas,
                "elapsed_s": round(time.time() - ep_t0, 2),
            }
            if gen_error is not None:
                rec["gen_error"] = gen_error
            out_rows.append(rec)

            if (local_i + 1) % 10 == 0 or (local_i + 1) == len(shard_items):
                print(
                    f"[InteractBench shard {args.shard_idx}] {local_i+1}/{len(shard_items)} "
                    f"({time.time()-t0:.1f}s) repair_gen={n_gen_repair} inject_gen={n_gen_inject}",
                    flush=True,
                )

            del cached_vision, field, delta_h_gen
            if (local_i + 1) % 20 == 0:
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        for zf in zip_cache.values():
            zf.close()

    tmp_out = args.out.with_suffix(args.out.suffix + f".tmp.{os.getpid()}")
    with tmp_out.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_out, args.out)

    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "shard_idx": args.shard_idx,
                "num_shards": args.num_shards,
                "count": len(out_rows),
                "n_gen_repair": n_gen_repair,
                "n_gen_inject": n_gen_inject,
                "elapsed_s": round(time.time() - t0, 2),
                "base_only": bool(args.base_only),
                "peft_adapter": str(args.peft_adapter) if args.peft_adapter else None,
                "merge_peft": bool(args.merge_peft and not args.base_only),
                "same_weight_keep": bool(use_swk),
                "disable_thinking": bool(args.disable_thinking),
                "max_new_tokens": int(max_new_tokens),
                "ode_steps": int(args.ode_steps),
                "feather_px": int(args.feather_px),
                "load_meta": evaluator.load_meta,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def merge_and_evaluate(args: argparse.Namespace) -> None:
    assert_heldout_allowed(
        [args.bench_jsonl],
        allow_heldout_final=args.allow_heldout_final,
        context="eval_iad_interact_bench:merge",
    )
    bench_episodes = _load_jsonl(args.bench_jsonl)
    preds_by_id: dict[str, dict[str, Any]] = {}
    shard_metas: list[dict[str, Any]] = []

    for sp in sorted(Path(p) for p in args.merge_shards):
        for r in _load_jsonl(sp):
            preds_by_id[str(r["episode_id"])] = r
        mp = sp.with_suffix(".meta.json")
        if mp.is_file():
            shard_metas.append(json.loads(mp.read_text(encoding="utf-8")))

    ordered_preds: list[dict[str, Any]] = []
    missing: list[str] = []
    for ep in bench_episodes:
        eid = str(ep["episode_id"])
        if eid in preds_by_id:
            ordered_preds.append(preds_by_id[eid])
        else:
            missing.append(eid)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} predictions when merging shards! First 5: {missing[:5]}")

    summary = evaluate_interact_bench_predictions(bench_episodes, ordered_preds)
    summary.update(_compute_routing_f1_metrics(summary["routing_confusion"]))
    summary["model_tag"] = args.model_tag or ("base_sensenova" if (shard_metas and shard_metas[0].get("base_only")) else "uniflow_iad")
    summary["benchmark"] = str(args.bench_jsonl.name)
    summary["merged_shards"] = len(args.merge_shards)
    if shard_metas:
        summary["protocol"] = {
            "base_only": shard_metas[0].get("base_only"),
            "peft_adapter": shard_metas[0].get("peft_adapter"),
            "merge_peft": shard_metas[0].get("merge_peft"),
            "same_weight_keep": shard_metas[0].get("same_weight_keep"),
            "disable_thinking": shard_metas[0].get("disable_thinking"),
            "max_new_tokens": shard_metas[0].get("max_new_tokens"),
            "ode_steps": shard_metas[0].get("ode_steps"),
            "feather_px": shard_metas[0].get("feather_px"),
            "load_meta": shard_metas[0].get("load_meta"),
            "total_repair_generated": sum(int(m.get("n_gen_repair", 0)) for m in shard_metas),
            "total_inject_generated": sum(int(m.get("n_gen_inject", 0)) for m in shard_metas),
            "max_shard_elapsed_s": max(float(m.get("elapsed_s", 0.0)) for m in shard_metas),
        }

    pred_out = Path(args.pred_out)
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    with pred_out.open("w", encoding="utf-8") as fh:
        for r in ordered_preds:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary_out = Path(args.summary_out)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"=== IAD-InteractBench SUMMARY ({summary['model_tag']}) ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_dataset"}, indent=2, ensure_ascii=False), flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench-jsonl", type=Path, default=DEFAULT_BENCH_JSONL)
    p.add_argument("--allow-heldout-final", action="store_true", help="REQUIRED to evaluate held-out IAD-InteractBench")
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sensenova-repo", type=Path, default=DEFAULT_SENSENOVA_REPO)
    p.add_argument("--base-only", action="store_true", help="Evaluate native Base SenseNova-U1.5 without PEFT or MoT-Bridge")
    p.add_argument("--peft-adapter", type=Path, default=None, help="Pure K=1 PEFT checkpoint dir (e.g. ckpt_step_000300)")
    p.add_argument("--merge-peft", action="store_true", help="Permanently merge PEFT adapter via merge_and_unload()")
    p.add_argument("--same-weight-keep", action="store_true", help="Force same_weight_keep=True for CGF & ODE generation")
    p.add_argument("--no-same-weight-keep", action="store_true", help="Force same_weight_keep=False")
    p.add_argument("--mot-bridge-ckpt", type=str, default="auto", help="Path to mot_bridge.pt, 'auto', or 'none'")
    p.add_argument("--disable-thinking", action="store_true", help="Enable Non-Thinking mode (<think>\\n\\n</think>\\n\\n prefix)")
    p.add_argument("--max-new-tokens", type=int, default=None, help="Default 512 (Non-Thinking) or 1024 (Thinking)")
    p.add_argument("--ode-steps", type=int, default=20, help="Euler ODE steps for triggered REPAIR/INJECT generation")
    p.add_argument("--repair-cfg-scale", type=float, default=3.5)
    p.add_argument("--inject-cfg-scale", type=float, default=3.5)
    p.add_argument("--feather-px", type=int, default=4)
    p.add_argument("--target-pixels", type=int, default=512 * 512)
    p.add_argument(
        "--use-native-self-repair-slot",
        action="store_true",
        default=False,
        help="Arm C zero-sidecar closed-loop self-repair input: generate 1 blind self-repair image before Turn-1 and insert as native slot (default False)",
    )
    p.add_argument(
        "--blind-repair-steps",
        type=int,
        default=1,
        help="Blind self-repair steps for --use-native-self-repair-slot (default 1 = 1-step fast_cgf x0_hat; >=2 = unclamped blind ODE)",
    )
    p.add_argument("--skip-image-gen", action="store_true", help="Skip ODE image synthesis (text/routing dry-run only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=8)
    p.add_argument("--gen-img-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="Per-shard output predictions JSONL")
    p.add_argument("--merge-shards", nargs="+", default=None, help="Merge shard JSONLs and run official deterministic evaluator")
    p.add_argument("--pred-out", type=Path, default=None, help="Merged predictions JSONL path")
    p.add_argument("--summary-out", type=Path, default=None, help="Merged evaluation summary JSON path")
    p.add_argument("--model-tag", type=str, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.merge_shards:
        if args.pred_out is None or args.summary_out is None:
            raise ValueError("--merge-shards requires both --pred-out and --summary-out.")
        merge_and_evaluate(args)
    else:
        if args.out is None:
            raise ValueError("Shard mode requires --out.")
        run_shard(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
