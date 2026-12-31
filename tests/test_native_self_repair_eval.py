"""Unit tests for Arm C zero-sidecar `--use-native-self-repair-slot` across all 3 eval harnesses."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image
import pytest

import tools.eval_iad_interact_bench as eib
import tools.eval_mmad_open as emo
import tools.eval_v3_source_dev as ev3


# ---------------------------------------------------------------------------
# 1. `eval_mmad_open.py`: MMAD MCQ, MMAD BBox, and `dev_open` (`run_open_bench`)
# ---------------------------------------------------------------------------


def test_eval_mmad_open_native_self_repair_mcq_bbox_and_dev_open(tmp_path: Path) -> None:
    # Build tiny MMAD root with 2 queries (q0 has 3 MCQ questions, q1 has 1 MCQ question)
    q0_rel = "ds_a/cat_x/test/defect/000.png"
    q1_rel = "ds_a/cat_x/test/defect/001.png"
    r0_rel = "ds_a/cat_x/train/good/000.png"
    for rel, rgb in ((q0_rel, (220, 20, 20)), (q1_rel, (200, 50, 20)), (r0_rel, (20, 200, 20))):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (24, 24), rgb).save(p)

    mmad_json = {
        q0_rel: {
            "similar_templates": [r0_rel],
            "random_templates": [r0_rel],
            "conversation": [
                {"Question": "Is there a defect?", "Options": {"A": "Yes", "B": "No"}, "Answer": "A", "type": "Anomaly Detection"},
                {"Question": "Defect type?", "Options": {"A": "Scratch", "B": "Stain"}, "Answer": "A", "type": "Defect Classification"},
                {"Question": "Where is it?", "Options": {"A": "Top", "B": "Bottom"}, "Answer": "A", "type": "Defect Localization"},
            ],
        },
        q1_rel: {
            "similar_templates": [r0_rel],
            "random_templates": [r0_rel],
            "conversation": [
                {"Question": "Is there a defect?", "Options": {"A": "Yes", "B": "No"}, "Answer": "A", "type": "Anomaly Detection"},
            ],
        },
    }
    (tmp_path / "mmad.json").write_text(json.dumps(mmad_json), encoding="utf-8")

    class _MockEval:
        mot_bridge = None
        calibrator = None
        same_weight_keep = True
        last_gen_meta = None

        def __init__(self) -> None:
            self.repair_calls: list[dict[str, Any]] = []
            self.gen_calls: list[dict[str, Any]] = []

        def generate_blind_self_repair(
            self, query_img: Image.Image, ref_imgs: list[Image.Image], ode_steps: int = 1, **kw: Any
        ) -> Image.Image:
            self.repair_calls.append({"q_rgb": query_img.getpixel((0, 0)), "n_refs": len(ref_imgs), "ode_steps": ode_steps})
            return Image.new("RGB", query_img.size, (10, 10, 240))

        def generate_response(
            self,
            images: list[Image.Image],
            prompt: str,
            query_img_index: int | None = None,
            vision_cache_key: Any = None,
            **kw: Any,
        ) -> str:
            self.gen_calls.append(
                {
                    "n_images": len(images),
                    "rgbs": [im.getpixel((0, 0)) for im in images],
                    "prompt": prompt,
                    "query_img_index": query_img_index,
                    "vision_cache_key": vision_cache_key,
                }
            )
            return "Verdict: defective\nBBox: [0.2, 0.2, 0.5, 0.5]\nAnswer: A"

    def _mcq_args(use_nsr: bool) -> SimpleNamespace:
        return SimpleNamespace(
            mmad_root=tmp_path,
            datasets=["ds_a"],
            max_samples=None,
            seed=0,
            shard_idx=0,
            num_shards=1,
            k_shot=1,
            template_mode="similar",
            field_intervention="aligned",
            use_counterfactual_evidence=False,
            cf_evidence_mode="full",
            ode_steps=16,
            run_repair_ode=False,
            cgf_peak_threshold=0.22,
            max_new_tokens=32,
            use_native_self_repair_slot=use_nsr,
            blind_repair_steps=1,
        )

    # A1. MCQ with --use-native-self-repair-slot=True: 3 questions on q0 share ONE blind repair!
    ev_on = _MockEval()
    emo.run_mmad_mcq(_mcq_args(True), ev_on)  # type: ignore[arg-type]
    assert len(ev_on.gen_calls) == 4
    assert len(ev_on.repair_calls) == 2  # q0 cached across 3 questions + q1 once!
    assert all(c["ode_steps"] == 1 for c in ev_on.repair_calls)
    for c in ev_on.gen_calls:
        assert c["n_images"] == 3
        assert c["rgbs"][0] == (20, 200, 20)   # ref
        assert c["rgbs"][2] == (10, 10, 240)   # blind self-repair appended last!
        assert c["query_img_index"] == 1       # strictly anchored on Query!
        assert "Image-3 (Blind Counterfactual Self-Repair): <image>" in c["prompt"]
        assert c["prompt"].count("<image>") == 3
    # Tier-1 vision_cache_key identical across all 3 MCQ questions on q0
    q0_keys = [c["vision_cache_key"] for c in ev_on.gen_calls if c["rgbs"][1] == (220, 20, 20)]
    assert len(q0_keys) == 3 and len(set(q0_keys)) == 1

    # A2. MCQ with --use-native-self-repair-slot=False (default): 0 blind repair calls, exact v2 behavior
    ev_off = _MockEval()
    emo.run_mmad_mcq(_mcq_args(False), ev_off)  # type: ignore[arg-type]
    assert len(ev_off.repair_calls) == 0
    assert all(c["n_images"] == 2 for c in ev_off.gen_calls)
    assert all("Blind Counterfactual Self-Repair" not in c["prompt"] for c in ev_off.gen_calls)

    # B. MMAD BBox with --use-native-self-repair-slot=True vs False
    bbox_json = tmp_path / "mmad_bbox.json"
    bbox_payload = {
        q0_rel: {
            "dataset": "ds_a",
            "category": "cat_x",
            "image_path": q0_rel,
            "similar_templates": [r0_rel],
            "random_templates": [r0_rel],
            "width": 24,
            "height": 24,
            "gt_boxes": [[4, 4, 12, 12]],
        }
    }
    bbox_json.write_text(json.dumps(bbox_payload), encoding="utf-8")
    for use_nsr in (True, False):
        ev_b = _MockEval()
        b_args = SimpleNamespace(
            mmad_root=tmp_path,
            data_jsonl=None,
            datasets=["ds_a"],
            max_samples=None,
            seed=0,
            shard_idx=0,
            num_shards=1,
            k_shot=1,
            template_mode="similar",
            field_intervention="aligned",
            use_counterfactual_evidence=False,
            cf_evidence_mode="full",
            ode_steps=16,
            run_repair_ode=False,
            cgf_peak_threshold=0.22,
            max_new_tokens=32,
            multi_box_prompt=False,
            bbox_coord_scale="norm1",
            use_native_self_repair_slot=use_nsr,
            blind_repair_steps=1,
        )
        emo.run_mmad_bbox(b_args, ev_b)  # type: ignore[arg-type]
        if use_nsr:
            assert len(ev_b.repair_calls) == 1
            assert ev_b.gen_calls[0]["n_images"] == 3
            assert ev_b.gen_calls[0]["query_img_index"] == 1
            assert "Image-3 (Blind Counterfactual Self-Repair): <image>" in ev_b.gen_calls[0]["prompt"]
            assert ev_b.gen_calls[0]["prompt"].count("<image>") == 3
        else:
            assert len(ev_b.repair_calls) == 0
            assert ev_b.gen_calls[0]["n_images"] == 2
            assert "Blind Counterfactual Self-Repair" not in ev_b.gen_calls[0]["prompt"]

    # C. dev_open (`run_open_bench`) with --use-native-self-repair-slot=True vs False
    dev_root = tmp_path / "reinad_dev"
    (dev_root / "eraser" / "train" / "good").mkdir(parents=True)
    (dev_root / "eraser" / "test" / "good").mkdir(parents=True)
    (dev_root / "eraser" / "test" / "scratch").mkdir(parents=True)
    (dev_root / "eraser" / "ground_truth" / "scratch").mkdir(parents=True)
    Image.new("RGB", (24, 24), (20, 200, 20)).save(dev_root / "eraser" / "train" / "good" / "000.png")
    Image.new("RGB", (24, 24), (20, 200, 20)).save(dev_root / "eraser" / "test" / "good" / "000.png")
    Image.new("RGB", (24, 24), (220, 20, 20)).save(dev_root / "eraser" / "test" / "scratch" / "000.png")
    m_im = Image.new("L", (24, 24), 0)
    for y in range(6, 14):
        for x in range(6, 14):
            m_im.putpixel((x, y), 255)
    m_im.save(dev_root / "eraser" / "ground_truth" / "scratch" / "000_mask.png")

    for use_nsr in (True, False):
        ev_o = _MockEval()
        o_args = SimpleNamespace(
            mode="dev_open",
            data_jsonl=None,
            dev_root=dev_root,
            dataset_name="reinad_dev",
            realiad_root=None,
            image_root=None,
            k_shot=1,
            max_samples=2,
            seed=0,
            shard_idx=0,
            num_shards=1,
            vlm_judge=False,
            field_intervention="aligned",
            use_counterfactual_evidence=False,
            cf_evidence_mode="full",
            ode_steps=16,
            run_repair_ode=False,
            cgf_peak_threshold=0.22,
            max_new_tokens=32,
            multi_box_prompt=False,
            bbox_coord_scale="norm1",
            use_native_self_repair_slot=use_nsr,
            blind_repair_steps=1,
        )
        emo.run_open_bench(o_args, ev_o)  # type: ignore[arg-type]
        if use_nsr:
            assert len(ev_o.repair_calls) == 2
            for c in ev_o.gen_calls:
                assert c["n_images"] == 3
                assert c["query_img_index"] == 1
                assert "Image-3 (Blind Counterfactual Self-Repair): <image>" in c["prompt"]
                assert c["prompt"].count("<image>") == 3
        else:
            assert len(ev_o.repair_calls) == 0
            assert all(c["n_images"] == 2 for c in ev_o.gen_calls)


# ---------------------------------------------------------------------------
# 2. `eval_v3_source_dev.py`: Axes 1-4 Native Slot + Axis 5 3-Way Control
# ---------------------------------------------------------------------------


def test_eval_v3_source_dev_native_self_repair_axes_and_axis5_3way_ablation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_dir = tmp_path / "dev_imgs"
    img_dir.mkdir(parents=True)
    r1_p = img_dir / "eraser_ref1.png"
    r2_p = img_dir / "eraser_ref2.png"
    q1_p = img_dir / "eraser_q1.png"
    q2_p = img_dir / "eraser_q2.png"
    Image.new("RGB", (24, 24), (20, 200, 20)).save(r1_p)
    Image.new("RGB", (24, 24), (30, 210, 30)).save(r2_p)
    Image.new("RGB", (24, 24), (220, 20, 20)).save(q1_p)
    Image.new("RGB", (24, 24), (40, 40, 220)).save(q2_p)

    # 5 dev items covering Axis 1, Axis 2 (2 ablation items; item 2 shares (r1, q1) with Axis 1!), Axis 3 (2-ref), Axis 4 (2-turn)
    suite_items = [
        {
            "id": "dev_a1_mcq_0",
            "axis": "fine_grained_mcq",
            "sub_axis": "anomaly_det",
            "source": "Real-IAD",
            "category": "eraser",
            "model_input": {
                "source": "Real-IAD",
                "category": "eraser",
                "image_path": str(q1_p),
                "ref_path": str(r1_p),
                "user_turns": ["Image-1:<image>\nImage-2:<image>\nIs there a defect?\nA. Yes\nB. No"],
            },
            "ground_truth": {"is_anomaly": True, "mcq_answer": "A"},
        },
        {
            "id": "dev_a2_ground_0",
            "axis": "multibox_grounding",
            "sub_axis": "single_box",
            "source": "Real-IAD",
            "category": "eraser",
            "model_input": {
                "source": "Real-IAD",
                "category": "eraser",
                "image_path": str(q1_p),  # same (r1_p, q1_p) as dev_a1_mcq_0 -> LRU cache hit!
                "ref_path": str(r1_p),
                "user_turns": ["Image-1:<image>\nImage-2:<image>\nLocalize any defect."],
            },
            "ground_truth": {"is_anomaly": True, "gt_boxes_norm": [[0.2, 0.2, 0.5, 0.5]], "in_blind_repair_ablation": True},
        },
        {
            "id": "dev_a2_ground_1",
            "axis": "multibox_grounding",
            "sub_axis": "normal",
            "source": "Real-IAD",
            "category": "eraser",
            "model_input": {
                "source": "Real-IAD",
                "category": "eraser",
                "image_path": str(q2_p),
                "ref_path": str(r1_p),
                "user_turns": ["Image-1:<image>\nImage-2:<image>\nLocalize any defect."],
            },
            "ground_truth": {"is_anomaly": False, "gt_boxes_norm": [], "in_blind_repair_ablation": True},
        },
        {
            "id": "dev_a3_rel_0",
            "axis": "relational_logical",
            "sub_axis": "missing_component",
            "source": "Real-IAD",
            "category": "eraser",
            "model_input": {
                "source": "Real-IAD",
                "category": "eraser",
                "image_path": str(q2_p),
                "ref_image_paths": [str(r1_p), str(r2_p)],  # 2 refs -> query_img_index=2, blind_repair=Image-4!
                "user_turns": ["Image-1:<image>\nImage-2:<image>\nImage-3:<image>\nCheck logical consistency."],
            },
            "ground_truth": {"is_anomaly": True, "gt_boxes_norm": [[0.1, 0.1, 0.3, 0.3]]},
        },
        {
            "id": "dev_a4_route_0",
            "axis": "turn_independent_routing",
            "sub_axis": "turn2_followup_edit",
            "source": "Real-IAD",
            "category": "eraser",
            "model_input": {
                "source": "Real-IAD",
                "category": "eraser",
                "image_path": str(q2_p),
                "ref_path": str(r2_p),
                "user_turns": [
                    "Image-1:<image>\nImage-2:<image>\nInspect first.",
                    "Now repair the defect.",
                ],
            },
            "ground_truth": {"expected_action": "REPAIR", "trigger_turn": 2},
        },
    ]
    suite_jsonl = tmp_path / "dev_suite.jsonl"
    suite_jsonl.write_text("\n".join(json.dumps(it) for it in suite_items) + "\n", encoding="utf-8")

    turn_calls: list[dict[str, Any]] = []

    def _fake_multiturn(
        evaluator: Any,
        images: list[Image.Image],
        history: list[tuple[str, str]],
        user_turn: str,
        query_img_index: int = 1,
        cached_vision: dict[str, Any] | None = None,
        **kw: Any,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        turn_calls.append(
            {
                "n_images": len(images),
                "rgbs": [im.getpixel((0, 0)) for im in images],
                "user_turn": user_turn,
                "query_img_index": query_img_index,
                "had_cached_vision": cached_vision is not None,
                "n_hist": len(history),
            }
        )
        tag = f"n{len(images)}_last{images[-1].getpixel((0, 0))[0]}"
        return f"Verdict: defective\nBBox: [0.2, 0.2, 0.5, 0.5]\nTag: {tag}", {"output_tokens": 8}, {"cached": True}

    monkeypatch.setattr(eib, "generate_multiturn_turn", _fake_multiturn)

    class _MockDevEval:
        mot_bridge = None
        same_weight_keep = True

        def __init__(self) -> None:
            self.repair_calls: list[dict[str, Any]] = []

        def generate_blind_self_repair(
            self, query_img: Image.Image, ref_imgs: list[Image.Image], ode_steps: int = 1, **kw: Any
        ) -> Image.Image:
            q_r = query_img.getpixel((0, 0))[0]
            self.repair_calls.append({"q_r": q_r, "n_refs": len(ref_imgs), "ode_steps": ode_steps})
            # Distinct color per query so aligned vs shuffled repair is unambiguously distinguishable!
            return Image.new("RGB", query_img.size, (q_r // 2 + 1, 99, 99))

    # Case A: `--use-native-self-repair-slot=True` + `--run-blind-repair-ablation=True` + `--blind-repair-steps=1`
    out_on = tmp_path / "shard_on.jsonl"
    ev_on = _MockDevEval()
    args_on = ev3.build_arg_parser().parse_args(
        [
            "--suite-jsonl", str(suite_jsonl),
            "--realiad-root", str(tmp_path),
            "--variety-root", str(tmp_path),
            "--use-native-self-repair-slot",
            "--blind-repair-steps", "1",
            "--run-blind-repair-ablation",
            "--disable-thinking",
            "--out", str(out_on),
        ]
    )
    ev3.run_eval_shard(args_on, evaluator_override=ev_on)

    # 4 unique (query, refs) pairs across 5 items (dev_a1_mcq_0 & dev_a2_ground_0 share (r1_p, q1_p) -> LRU hit!)
    assert len(ev_on.repair_calls) == 4
    assert all(c["ode_steps"] == 1 for c in ev_on.repair_calls)

    # Check Axis 3 (2 refs + query + blind_repair = 4 images, query_img_index == 2!)
    a3_call = [c for c in turn_calls if "Check logical consistency" in c["user_turn"]][0]
    assert a3_call["n_images"] == 4
    assert a3_call["query_img_index"] == 2
    assert "Image-4 (Blind Counterfactual Self-Repair): <image>" in a3_call["user_turn"]
    assert a3_call["user_turn"].count("<image>") == 4

    # Check Axis 4 Turn-1 & Turn-2 reuse cached_vision with 3 images & query_img_index == 1
    a4_t1 = [c for c in turn_calls if "Inspect first" in c["user_turn"]][0]
    a4_t2 = [c for c in turn_calls if "Now repair the defect" in c["user_turn"]][0]
    assert a4_t1["n_images"] == 3 and a4_t1["query_img_index"] == 1 and not a4_t1["had_cached_vision"]
    assert a4_t2["n_images"] == 3 and a4_t2["query_img_index"] == 1 and a4_t2["had_cached_vision"]

    # Check Axis 5 3-way causal control: query_only (2 imgs) vs aligned_repair (own rep) vs shuffled_repair (partner rep)!
    br_on = json.loads(out_on.with_suffix(".blind_repair.json").read_text(encoding="utf-8"))
    assert len(br_on["query_only"]) == 2
    assert len(br_on["aligned_repair"]) == 2
    assert len(br_on["shuffled_repair"]) == 2
    # Item 0 has q1 (r=220 -> rep_r=111), Item 1 has q2 (r=40 -> rep_r=21)
    assert "n2_last220" in br_on["query_only"][0]["assistant_turns"][0]
    assert "n3_last111" in br_on["aligned_repair"][0]["assistant_turns"][0]
    assert "n3_last21" in br_on["shuffled_repair"][0]["assistant_turns"][0]
    assert "n2_last40" in br_on["query_only"][1]["assistant_turns"][0]
    assert "n3_last21" in br_on["aligned_repair"][1]["assistant_turns"][0]
    assert "n3_last111" in br_on["shuffled_repair"][1]["assistant_turns"][0]

    # Case B: `--use-native-self-repair-slot=False` (default) + `--run-blind-repair-ablation=False` -> 0 blind repair calls!
    turn_calls.clear()
    out_off = tmp_path / "shard_off.jsonl"
    ev_off = _MockDevEval()
    args_off = ev3.build_arg_parser().parse_args(
        [
            "--suite-jsonl", str(suite_jsonl),
            "--realiad-root", str(tmp_path),
            "--variety-root", str(tmp_path),
            "--disable-thinking",
            "--out", str(out_off),
        ]
    )
    ev3.run_eval_shard(args_off, evaluator_override=ev_off)
    assert len(ev_off.repair_calls) == 0
    assert all("Blind Counterfactual Self-Repair" not in c["user_turn"] for c in turn_calls)


# ---------------------------------------------------------------------------
# 3. `eval_iad_interact_bench.py`: Single Blind Repair Before Turn-1 + Turn-2 Reuse
# ---------------------------------------------------------------------------


def test_eval_iad_interact_bench_native_self_repair_multiturn_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zp = tmp_path / "bench_imgs.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for name, rgb in (("ref.png", (20, 200, 20)), ("q.png", (220, 20, 20))):
            buf = io.BytesIO()
            Image.new("RGB", (24, 24), rgb).save(buf, format="PNG")
            zf.writestr(name, buf.getvalue())

    ep = {
        "episode_id": "ep_001",
        "dataset": "MVTec-AD",
        "category": "bottle",
        "model_input": {
            "images": [
                {"zip_path": str(zp), "member": "ref.png"},
                {"zip_path": str(zp), "member": "q.png"},
            ],
            "user_turns": [
                "Image-1:<image>\nImage-2:<image>\nInspect Image-2.",
                "Now repair the scratch.",
            ],
        },
        "ground_truth": {"expected_action": "REPAIR"},
    }
    bench_jsonl = tmp_path / "bench.jsonl"
    bench_jsonl.write_text(json.dumps(ep) + "\n", encoding="utf-8")

    calls: list[dict[str, Any]] = []

    def _fake_turn(
        evaluator: Any,
        images: list[Image.Image],
        history: list[tuple[str, str]],
        user_turn: str,
        query_img_index: int = 1,
        cached_vision: dict[str, Any] | None = None,
        **kw: Any,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        calls.append(
            {
                "n_images": len(images),
                "image_ids": [id(im) for im in images],
                "user_turn": user_turn,
                "query_img_index": query_img_index,
                "cached_vision": cached_vision,
            }
        )
        return "Verdict: normal\nAction: NONE", {"output_tokens": 5}, {"marker": "turn1_vis"}

    monkeypatch.setattr(eib, "generate_multiturn_turn", _fake_turn)

    class _MockInteractEval:
        mot_bridge = None
        same_weight_keep = True
        load_meta: dict[str, Any] = {}

        def __init__(self) -> None:
            self.repair_calls: list[int] = []

        def generate_blind_self_repair(
            self, query_img: Image.Image, ref_imgs: list[Image.Image], ode_steps: int = 1, **kw: Any
        ) -> Image.Image:
            self.repair_calls.append(int(ode_steps))
            return Image.new("RGB", query_img.size, (10, 10, 230))

    # Enabled: blind repair called ONCE before Turn-1; Turn-2 reuses exact images & cached_vision!
    ev_on = _MockInteractEval()
    args_on = eib.build_arg_parser().parse_args(
        [
            "--bench-jsonl", str(bench_jsonl),
            "--allow-heldout-final",
            "--base-only",
            "--use-native-self-repair-slot",
            "--blind-repair-steps", "1",
            "--skip-image-gen",
            "--num-shards", "1",
            "--shard-idx", "0",
            "--out", str(tmp_path / "out_on.jsonl"),
        ]
    )
    eib.run_shard(args_on, evaluator_override=ev_on)
    assert ev_on.repair_calls == [1]
    assert len(calls) == 2
    assert calls[0]["n_images"] == 3 and calls[0]["query_img_index"] == 1 and calls[0]["cached_vision"] is None
    assert "Image-3 (Blind Counterfactual Self-Repair): <image>" in calls[0]["user_turn"]
    assert calls[0]["user_turn"].count("<image>") == 3
    assert calls[1]["n_images"] == 3 and calls[1]["query_img_index"] == 1
    assert calls[1]["image_ids"] == calls[0]["image_ids"]  # exact same repair PIL reused!
    assert calls[1]["cached_vision"] == {"marker": "turn1_vis"}

    # Disabled (default): 0 blind repair calls, exact v2 behavior
    calls.clear()
    ev_off = _MockInteractEval()
    args_off = eib.build_arg_parser().parse_args(
        [
            "--bench-jsonl", str(bench_jsonl),
            "--allow-heldout-final",
            "--base-only",
            "--skip-image-gen",
            "--num-shards", "1",
            "--shard-idx", "0",
            "--out", str(tmp_path / "out_off.jsonl"),
        ]
    )
    eib.run_shard(args_off, evaluator_override=ev_off)
    assert ev_off.repair_calls == []
    assert len(calls) == 2
    assert all(c["n_images"] == 2 for c in calls)
    assert "Blind Counterfactual Self-Repair" not in calls[0]["user_turn"]


# ---------------------------------------------------------------------------
# 4. Strict Backward-Compatible Defaults Across All 3 CLI Parsers
# ---------------------------------------------------------------------------


def test_cli_defaults_preserve_false_and_1step() -> None:
    a_v3 = ev3.build_arg_parser().parse_args([])
    assert a_v3.use_native_self_repair_slot is False
    assert a_v3.blind_repair_steps == 1

    a_mmad = emo.build_arg_parser().parse_args(["--mode", "mmad_mcq", "--out", "/tmp/x.json"])
    assert a_mmad.use_native_self_repair_slot is False
    assert a_mmad.blind_repair_steps == 1

    a_int = eib.build_arg_parser().parse_args([])
    assert a_int.use_native_self_repair_slot is False
    assert a_int.blind_repair_steps == 1
