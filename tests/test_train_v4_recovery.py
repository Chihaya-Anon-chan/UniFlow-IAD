"""Golden CPU unit tests for UniFlow-IAD Path-2 recovery SFT (`tools/train_v4_recovery.py`).

Covers all 3 core Stage-2 anchoring tests:
1. Freeze boundary (`mot_gen` LoRA-A & LoRA-B bit-identical `max_abs_diff == 0.0`,
   differentiated `und` LoRA-A / LoRA-B learning rates, PEFT export preservation).
2. Exact preemption resume parity (`4 + 4 == 8`: step sample sequences, scheduler
   LRs, and final weights within `< 1e-6`, plus atomic `.partial -> .pt` &
   milestone `--save-candidates` retention).
3. Group & swap-pair integrity across multi-rank DDP / grad_accum / resume,
   `L_swap` symmetry & gradient flow to both `AB` and `BA` sides, batched
   (`B > 1`) per-sample token weighting, and strict non-MCQ `L_anchor` isolation.
"""

from __future__ import annotations

import copy
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
import pytest
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.train_v4_recovery import (
    ForwardBatchOutput,
    V4RecoveryBatchScheduler,
    V4RecoveryConfig,
    V4RecoveryTrainer,
    assert_mot_gen_bitwise_unchanged,
    build_v4_batch_token_weights,
    build_v4_recovery_param_groups,
    compute_non_mcq_anchor_kl_loss,
    compute_normalized_kv_l2_loss,
    compute_per_sample_weighted_ce,
    compute_swap_consistency_loss,
    export_v4_peft_adapter_atomic,
    find_latest_v4_checkpoint,
    snapshot_mot_gen_state,
)


# ---------------------------------------------------------------------------
# Lightweight CPU Toy Tokenizer, Toy MoT LoRA Model & Synthetic Dataset
# ---------------------------------------------------------------------------


class ToyTokenizer:
    """Minimal word-level tokenizer supporting exact encode/decode & `Answer: X` single-token letters."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {
            "<pad>": 0,
            "<bos>": 1,
            "Answer:": 2,
            " A": 3,
            " B": 4,
            " C": 5,
            " D": 6,
            " because": 7,
            " scratch": 8,
            " detected": 9,
            " surface": 10,
            " normal": 11,
            "Verdict:": 12,
            " anomaly": 13,
            "\n": 14,
            "BBox:": 15,
            " [10,20,30,40]": 16,
            "Analysis:": 17,
            " clear": 18,
            "Action:": 19,
            " <GEN_REPAIR>": 20,
            "<img>": 21,
            "Logical:": 22,
            " count": 23,
            " matches": 24,
            " part": 25,
            " missing": 26,
            " fine": 27,
            "<think>": 28,
            "</think>": 29,
        }
        self.id_to_tok: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.img_token_id: int = self.vocab["<img>"]
        self.vocab_size: int = len(self.vocab)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        ids: list[int] = []
        i = 0
        # Greedy longest-match tokenization
        keys_sorted = sorted(self.vocab.keys(), key=len, reverse=True)
        while i < len(text):
            matched = False
            for tok in keys_sorted:
                if text.startswith(tok, i):
                    ids.append(self.vocab[tok])
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                raise KeyError(f"ToyTokenizer cannot tokenize remaining text: {text[i:]!r}")
        return {"input_ids": ids}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.id_to_tok[int(i)] for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab[tok]


class ToyLoraLinear(nn.Module):
    """Toy projection carrying PEFT-style `lora_A.<adapter>.weight` & `lora_B.<adapter>.weight`."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 4, adapter_name: str = "default") -> None:
        super().__init__()
        self.base_weight = nn.Parameter(torch.randn(out_dim, in_dim) * 0.05)
        self.lora_A = nn.ModuleDict({adapter_name: nn.Linear(in_dim, rank, bias=False)})
        self.lora_B = nn.ModuleDict({adapter_name: nn.Linear(rank, out_dim, bias=False)})
        # Non-zero init for both A and B so gradients flow into A & B from step 1
        nn.init.normal_(self.lora_A[adapter_name].weight, std=0.05)
        nn.init.normal_(self.lora_B[adapter_name].weight, std=0.05)
        self.adapter_name = adapter_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.base_weight)
        delta = self.lora_B[self.adapter_name](self.lora_A[self.adapter_name](x))
        return base + delta


class ToyAttnBlock(nn.Module):
    def __init__(self, dim: int, rank: int = 4, adapter_name: str = "default") -> None:
        super().__init__()
        self.q_proj = ToyLoraLinear(dim, dim, rank, adapter_name)
        self.k_proj = ToyLoraLinear(dim, dim, rank, adapter_name)
        self.v_proj = ToyLoraLinear(dim, dim, rank, adapter_name)
        self.o_proj = ToyLoraLinear(dim, dim, rank, adapter_name)
        self.q_proj_mot_gen = ToyLoraLinear(dim, dim, rank, adapter_name)
        self.k_proj_mot_gen = ToyLoraLinear(dim, dim, rank, adapter_name)
        self.v_proj_mot_gen = ToyLoraLinear(dim, dim, rank, adapter_name)
        self.o_proj_mot_gen = ToyLoraLinear(dim, dim, rank, adapter_name)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Intentionally include BOTH und AND mot_gen paths in the forward graph so any
        # freeze leak immediately produces non-zero grads on mot_gen LoRA-A or LoRA-B!
        k = self.k_proj(x)
        v = self.v_proj(x)
        h_und = self.o_proj(self.q_proj(x) + 0.5 * k + 0.5 * v)
        h_gen = self.o_proj_mot_gen(self.q_proj_mot_gen(x) + self.k_proj_mot_gen(x) + self.v_proj_mot_gen(x))
        return x + 0.1 * (h_und + 0.25 * h_gen), k, v


class ToyMlpBlock(nn.Module):
    def __init__(self, dim: int, rank: int = 4, adapter_name: str = "default") -> None:
        super().__init__()
        self.gate_proj = ToyLoraLinear(dim, dim, rank, adapter_name)
        self.up_proj = ToyLoraLinear(dim, dim, rank, adapter_name)
        self.down_proj = ToyLoraLinear(dim, dim, rank, adapter_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ToyDecoderLayer(nn.Module):
    def __init__(self, dim: int, rank: int = 4, adapter_name: str = "default") -> None:
        super().__init__()
        self.self_attn = ToyAttnBlock(dim, rank, adapter_name)
        self.mlp = ToyMlpBlock(dim, rank, adapter_name)
        self.mlp_mot_gen = ToyMlpBlock(dim, rank, adapter_name)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, k, v = self.self_attn(x)
        # Again deliberately wire mlp_mot_gen into the forward graph to torture-test freeze!
        out = h + 0.1 * (self.mlp(h) + 0.25 * self.mlp_mot_gen(h))
        return out, k, v


class ToyMoTModel(nn.Module):
    """Toy SenseNova-style MoT model with `und` + `mot_gen` LoRA-A/B & prefix KV output."""

    def __init__(self, vocab_size: int, dim: int = 16, num_layers: int = 2, rank: int = 4, adapter_name: str = "default") -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([ToyDecoderLayer(dim, rank, adapter_name) for _ in range(num_layers)])
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        h = self.embed_tokens(input_ids)
        kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            h, k, v = layer(h)
            kvs.append((k, v))
        logits = self.lm_head(h)
        return logits, kvs


def _make_toy_dataset(tok: ToyTokenizer, *, n_groups: int = 6, n_swap_pairs: int = 8) -> list[dict[str, Any]]:
    """Build a synthetic 4-bucket dataset containing 4-image groups, A/B swap pairs, Box, Action, Logical."""
    records: list[dict[str, Any]] = []

    # 4-image shared-option MCQ groups (each group has 4 members A/B/C/D)
    for g in range(n_groups):
        gid = f"grp_{g:03d}"
        for ch in ("A", "B", "C", "D"):
            text = f"Answer: {ch} because scratch detected"
            records.append(
                {
                    "id": f"{gid}_{ch}",
                    "task_bucket": "mcq",
                    "group_id": gid,
                    "mcq_answer": ch,
                    "has_explanation": True,
                    "assistant_target": text,
                    "prompt_ids": [tok.vocab["<bos>"], tok.vocab[" surface"]],
                    "target_ids": tok(text)["input_ids"],
                }
            )

    # Same-image A/B dual-order swap pairs (each pair has 2 members AB and BA;
    # mirrors `build_v4_recovery_dataset.py` where `group_id == swap_pair_id`)
    for p in range(n_swap_pairs):
        spid = f"swap_{p:03d}"
        for order, ch in (("AB", "A"), ("BA", "B")):
            text = f"Answer: {ch} because surface scratch"
            records.append(
                {
                    "id": f"{spid}_{order}",
                    "task_bucket": "mcq",
                    "swap_pair_id": spid,
                    "group_id": spid,
                    "swap_order": order,
                    "mcq_answer": ch,
                    "has_explanation": True,
                    "assistant_target": text,
                    "prompt_ids": [tok.vocab["<bos>"], tok.vocab[" normal"]],
                    "target_ids": tok(text)["input_ids"],
                }
            )

    # Pure short MCQ singles
    for s in range(8):
        ch = ("A", "B", "C", "D")[s % 4]
        text = f"Answer: {ch}"
        records.append(
            {
                "id": f"mcq_short_{s:03d}",
                "task_bucket": "mcq",
                "mcq_answer": ch,
                "has_explanation": False,
                "assistant_target": text,
                "prompt_ids": [tok.vocab["<bos>"], tok.vocab[" normal"]],
                "target_ids": tok(text)["input_ids"],
            }
        )

    # Box samples
    for i in range(20):
        text = "Analysis: clear\nVerdict: anomaly\nBBox: [10,20,30,40]"
        records.append(
            {
                "id": f"box_{i:03d}",
                "task_bucket": "box",
                "assistant_target": text,
                "prompt_ids": [tok.vocab["<bos>"], tok.vocab[" surface"]],
                "target_ids": tok(text)["input_ids"],
            }
        )

    # Action samples (with native <img>)
    for i in range(16):
        text = "Analysis: clear\nAction: <GEN_REPAIR><img>"
        records.append(
            {
                "id": f"act_{i:03d}",
                "task_bucket": "action",
                "assistant_target": text,
                "prompt_ids": [tok.vocab["<bos>"], tok.vocab[" scratch"]],
                "target_ids": tok(text)["input_ids"],
            }
        )

    # Logical samples
    for i in range(8):
        text = "Logical: count matches\nVerdict: normal"
        records.append(
            {
                "id": f"log_{i:03d}",
                "task_bucket": "logical",
                "assistant_target": text,
                "prompt_ids": [tok.vocab["<bos>"], tok.vocab[" part"]],
                "target_ids": tok(text)["input_ids"],
            }
        )

    return records


def _collate_toy_records(records: Sequence[Mapping[str, Any]], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    seqs_in: list[list[int]] = []
    seqs_lbl: list[list[int]] = []
    for r in records:
        p = list(r["prompt_ids"])
        t = list(r["target_ids"])
        seqs_in.append(p + t)
        seqs_lbl.append([-100] * len(p) + t)
    max_len = max(len(x) for x in seqs_in)
    in_t = torch.full((len(records), max_len), pad_id, dtype=torch.long)
    lbl_t = torch.full((len(records), max_len), -100, dtype=torch.long)
    for i, (si, sl) in enumerate(zip(seqs_in, seqs_lbl)):
        in_t[i, : len(si)] = torch.tensor(si, dtype=torch.long)
        lbl_t[i, : len(sl)] = torch.tensor(sl, dtype=torch.long)
    return in_t, lbl_t


# ---------------------------------------------------------------------------
# Golden Test 1: Ironclad `mot_gen` Freeze Boundary & Differentiated LR
# ---------------------------------------------------------------------------


def test_golden1_mot_gen_ironclad_freeze_and_diff_lr(tmp_path: Path) -> None:
    torch.manual_seed(123)
    tok = ToyTokenizer()
    model = ToyMoTModel(vocab_size=tok.vocab_size, dim=16, num_layers=2, rank=4, adapter_name="default")

    # Simulate PEFT loading `armB s300` where ALL parameters initially have requires_grad=True
    for p in model.parameters():
        p.requires_grad_(True)

    # 2 layers * (4 attn_mot_gen + 3 mlp_mot_gen) * 3 params each (base_weight, lora_A, lora_B) = 42 mot_gen tensors
    # of which 2 * 7 * 2 = 28 are mot_gen LoRA-A/B tensors (14 A + 14 B).
    mot_gen_before = snapshot_mot_gen_state(model)
    assert len(mot_gen_before) == 42
    assert sum(1 for k in mot_gen_before if ".lora_A." in k) == 14
    assert sum(1 for k in mot_gen_before if ".lora_B." in k) == 14

    lr_a = 2e-6
    lr_b = 8e-6
    param_groups, report = build_v4_recovery_param_groups(
        model,
        lr_a=lr_a,
        lr_b=lr_b,
        weight_decay=0.01,
        adapter_name="default",
        expected_mot_gen_tensors=28,
    )
    assert report["mot_gen_frozen_tensors"] == 42
    assert report["mot_gen_active_lora_frozen"] == 28
    assert report["mot_gen_a_frozen"] == 14
    assert report["mot_gen_b_frozen"] == 14
    assert report["und_a_tensors"] == 14
    assert report["und_b_tensors"] == 14
    assert report["audit"]["mot_gen_in_optimizer"] == 0
    assert [g["name"] for g in param_groups] == ["und_lora_a", "und_lora_b"]
    assert param_groups[0]["lr"] == pytest.approx(lr_a)
    assert param_groups[1]["lr"] == pytest.approx(lr_b)

    # Snapshot initial und LoRA-A & LoRA-B weights
    und_a_init = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad and ".lora_A." in n}
    und_b_init = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad and ".lora_B." in n}

    # Use zero weight_decay on a clean 1-step check to verify exact lr_b / lr_a update step ratio,
    # then run 6 steps with full AdamW (weight_decay=0.01).
    opt_zero_wd = torch.optim.AdamW(
        [
            {"name": "und_lora_a", "params": param_groups[0]["params"], "lr": lr_a, "weight_decay": 0.0},
            {"name": "und_lora_b", "params": param_groups[1]["params"], "lr": lr_b, "weight_decay": 0.0},
        ]
    )
    x = torch.tensor([[1, 2, 3, 7, 8], [1, 12, 13, 15, 16]], dtype=torch.long)
    logits, _ = model(x)
    loss = logits.pow(2).mean()
    loss.backward()
    # Assert zero gradient on EVERY mot_gen parameter (A, B, and base)
    for name, p in model.named_parameters():
        if name in mot_gen_before:
            assert p.requires_grad is False
            assert p.grad is None, f"mot_gen param {name} unexpectedly received a gradient!"
    opt_zero_wd.step()
    opt_zero_wd.zero_grad(set_to_none=True)

    # On Adam step 1 with eps=1e-8 and non-trivial grads, |delta_w| ~= lr per element
    a_step_norms = [float((p.detach() - und_a_init[n]).abs().max().item()) for n, p in model.named_parameters() if n in und_a_init]
    b_step_norms = [float((p.detach() - und_b_init[n]).abs().max().item()) for n, p in model.named_parameters() if n in und_b_init]
    assert min(a_step_norms) > 0.0 and min(b_step_norms) > 0.0
    # Ratio of step magnitudes closely reflects lr_b / lr_a == 4.0
    ratio = float(np.median(b_step_norms)) / float(np.median(a_step_norms))
    assert 3.5 < ratio < 4.5, f"Expected differentiated LR ratio ~4.0, got {ratio:.3f}"

    # Run 6 additional steps with real recipe AdamW (weight_decay=0.01)
    optimizer = torch.optim.AdamW(param_groups)
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        (logits.pow(2).mean() + logits.abs().mean()).backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in param_groups for p in g["params"]], max_norm=1.0, error_if_nonfinite=True
        )
        optimizer.step()

    # Ironclad verification: EVERY mot_gen tensor (including A and B) has max_abs_diff == 0.0
    check = assert_mot_gen_bitwise_unchanged(model, mot_gen_before)
    assert check["checked_tensors"] == 42
    assert check["max_abs_diff"] == 0.0

    # Verify exported adapter safetensors preserves mot_gen bit-identically
    export_dir = export_v4_peft_adapter_atomic(
        model,
        tmp_path / "exported_adapter",
        mot_gen_snapshot=mot_gen_before,
        adapter_name="default",
    )
    exported_sd = load_file(str(export_dir / "adapter_model.safetensors"), device="cpu")
    for k, ref in mot_gen_before.items():
        if k in exported_sd:
            assert torch.equal(exported_sd[k], ref), f"Exported mot_gen tensor {k} drifted!"


# ---------------------------------------------------------------------------
# Golden Test 2: Exact Preemption Resume Parity (`4 + 4 == 8`)
# ---------------------------------------------------------------------------


def _build_toy_trainer(
    *,
    init_state_dict: dict[str, torch.Tensor],
    teacher_model: ToyMoTModel,
    records: list[dict[str, Any]],
    tok: ToyTokenizer,
    out_dir: Path,
    seed: int = 777,
    save_every: int = 4,
    save_candidates: tuple[int, ...] = (4, 8),
) -> tuple[ToyMoTModel, V4RecoveryTrainer]:
    model = ToyMoTModel(vocab_size=tok.vocab_size, dim=16, num_layers=2, rank=4, adapter_name="default")
    model.load_state_dict(copy.deepcopy(init_state_dict))

    cfg = V4RecoveryConfig(
        steps=8,
        global_batch_size=16,
        micro_batch_size=4,
        grad_accum=4,
        world_size=1,
        lr_a=2e-4,
        lr_b=8e-4,
        weight_decay=0.01,
        grad_clip=1.0,
        warmup_steps=2,
        min_lr_ratio=0.20,
        w_swap=0.20,
        w_anchor=0.10,
        w_kv=0.05,
        kv_every=4,
        mcq_answer_share=0.35,
        box_decision_weight=2.5,
        action_type_weight=3.0,
        img_token_weight=4.0,
        img_token_id=tok.img_token_id,
        save_every=save_every,
        save_candidates=save_candidates,
        keep_last_ckpts=1,
        seed=seed,
        adapter_name="default",
    )

    def _fwd(mb_indices: Sequence[int], mb_records: Sequence[Mapping[str, Any]]) -> ForwardBatchOutput:
        in_ids, labels = _collate_toy_records(mb_records)
        # Deliberately touch global torch RNG inside forward (e.g., stochastic input noise)
        # to prove RNG state capture/restore gives exact 4+4 == 8 parity!
        s_logits, _ = model(in_ids)
        noise = torch.randn_like(s_logits) * 1e-3
        s_logits = s_logits + noise
        with torch.no_grad():
            t_logits, _ = teacher_model(in_ids)
        return ForwardBatchOutput(logits=s_logits, labels=labels, teacher_logits=t_logits)

    def _kv_fn(step: int, plan: Any) -> torch.Tensor:
        probe_rec = records[plan.global_indices[0]]
        in_ids, _ = _collate_toy_records([probe_rec])
        _, s_kv = model(in_ids)
        with torch.no_grad():
            _, t_kv = teacher_model(in_ids)
        return compute_normalized_kv_l2_loss(s_kv, t_kv)

    trainer = V4RecoveryTrainer(
        model=model,
        records=records,
        tokenizer=tok,
        config=cfg,
        forward_micro_batch_fn=_fwd,
        kv_loss_fn=_kv_fn,
        out_dir=out_dir,
        rank=0,
        adapter_name_for_freeze="default",
    )
    return model, trainer


def test_golden2_exact_4_plus_4_equals_8_resume_parity(tmp_path: Path) -> None:
    tok = ToyTokenizer()
    records = _make_toy_dataset(tok, n_groups=6, n_swap_pairs=8)

    # Fixed initial weights + frozen teacher copy
    torch.manual_seed(2026)
    base_model = ToyMoTModel(vocab_size=tok.vocab_size, dim=16, num_layers=2, rank=4, adapter_name="default")
    init_sd = copy.deepcopy(base_model.state_dict())
    teacher = copy.deepcopy(base_model)
    teacher.requires_grad_(False)
    teacher.eval()

    # Run A: continuous 8 steps
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    model_a, trainer_a = _build_toy_trainer(
        init_state_dict=init_sd,
        teacher_model=teacher,
        records=records,
        tok=tok,
        out_dir=tmp_path / "run_continuous",
    )
    logs_a = trainer_a.run(max_steps=8)
    assert len(logs_a) == 8
    assert logs_a[3]["kv_triggered"] is True and logs_a[7]["kv_triggered"] is True
    assert logs_a[0]["kv_triggered"] is False

    # Run B: 4 steps -> atomic checkpoint -> fresh objects -> resume -> 4 more steps
    run_b_dir = tmp_path / "run_resumed"
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    _, trainer_b1 = _build_toy_trainer(
        init_state_dict=init_sd,
        teacher_model=teacher,
        records=records,
        tok=tok,
        out_dir=run_b_dir,
    )
    logs_b1 = trainer_b1.run(max_steps=4)
    assert len(logs_b1) == 4

    # Verify atomic checkpoint committed cleanly (no leftover .partial files)
    ckpt4 = find_latest_v4_checkpoint(run_b_dir)
    assert ckpt4 is not None and ckpt4.name == "ckpt_step_000004"
    assert not list(run_b_dir.rglob("*.partial*"))
    assert (run_b_dir / "candidates" / "step_000004" / "adapter_model.safetensors").is_file()

    # Corrupt global RNGs before resume to prove checkpoint RNG restore is what makes 4+4 == 8!
    random.seed(123456)
    np.random.seed(123456)
    torch.manual_seed(123456)

    model_b2, trainer_b2 = _build_toy_trainer(
        init_state_dict=init_sd,
        teacher_model=teacher,
        records=records,
        tok=tok,
        out_dir=run_b_dir,
    )
    resumed_step = trainer_b2.resume_if_available(mode="must", map_location="cpu")
    assert resumed_step == 4
    logs_b2 = trainer_b2.run(max_steps=8)
    logs_b = logs_b1 + logs_b2
    assert len(logs_b) == 8

    # Both milestone candidates (4 and 8) must remain intact even with keep_last_ckpts=1
    assert (run_b_dir / "candidates" / "step_000004" / "COMPLETE").is_file()
    assert (run_b_dir / "candidates" / "step_000008" / "COMPLETE").is_file()
    assert not list(run_b_dir.rglob("*.partial*"))

    # 1. Every step's drawn sample sequence & micro-batch ordering is identical
    for s_idx in range(8):
        assert logs_b[s_idx]["global_indices"] == logs_a[s_idx]["global_indices"], f"Sample mismatch at step {s_idx + 1}"
        assert logs_b[s_idx]["local_micro_batches"] == logs_a[s_idx]["local_micro_batches"]
        # 2. Scheduler LRs match identically across both param groups
        for gname in ("und_lora_a", "und_lora_b"):
            assert logs_b[s_idx]["lrs"][gname] == pytest.approx(logs_a[s_idx]["lrs"][gname], abs=1e-12)

    # 3. Every parameter tensor matches within < 1e-6
    sd_a = model_a.state_dict()
    sd_b = model_b2.state_dict()
    assert set(sd_a.keys()) == set(sd_b.keys())
    max_err = 0.0
    for k in sd_a:
        err = float((sd_a[k].float() - sd_b[k].float()).abs().max().item())
        max_err = max(max_err, err)
        assert err < 1e-6, f"Parameter {k} diverged on 4+4 vs 8 resume: max_abs_diff={err:.3e}"


# ---------------------------------------------------------------------------
# Golden Test 3: Group/Swap Integrity + L_swap Symmetry & Grad + Batched Weights
# ---------------------------------------------------------------------------


def test_golden3a_group_and_swap_pair_integrity_ddp_accum_resume() -> None:
    tok = ToyTokenizer()
    records = _make_toy_dataset(tok, n_groups=10, n_swap_pairs=12)

    # Test 8-rank DDP (global_batch=64 = 8 * 2 * 4) AND 4-rank DDP (global_batch=16 = 4 * 2 * 2)
    for world_size, mb_size, grad_accum in ((8, 2, 4), (4, 2, 2)):
        gbs = world_size * mb_size * grad_accum
        sched_full = V4RecoveryBatchScheduler(
            records,
            global_batch_size=gbs,
            world_size=world_size,
            micro_batch_size=mb_size,
            grad_accum=grad_accum,
            seed=314,
        )
        plans_full = [sched_full.next_step_plan() for _ in range(6)]

        # Also run 3 steps -> serialize cursor -> restore -> 3 steps and assert exact equality
        sched_split = V4RecoveryBatchScheduler(
            records,
            global_batch_size=gbs,
            world_size=world_size,
            micro_batch_size=mb_size,
            grad_accum=grad_accum,
            seed=314,
        )
        first3 = [sched_split.next_step_plan() for _ in range(3)]
        saved_cursor = copy.deepcopy(sched_split.state_dict())

        sched_restored = V4RecoveryBatchScheduler(
            records,
            global_batch_size=gbs,
            world_size=world_size,
            micro_batch_size=mb_size,
            grad_accum=grad_accum,
            seed=99999,  # different initial seed; load_state_dict must overwrite cleanly
        )
        sched_restored.load_state_dict(saved_cursor)
        last3 = [sched_restored.next_step_plan() for _ in range(3)]
        plans_split = first3 + last3

        for p_full, p_split in zip(plans_full, plans_split):
            assert p_split.rank_micro_batches == p_full.rank_micro_batches
            assert p_split.global_indices == p_full.global_indices

            # 1. Exact global batch geometry
            assert len(p_full.global_indices) == gbs
            assert len(p_full.rank_micro_batches) == world_size
            for r_mbs in p_full.rank_micro_batches:
                assert len(r_mbs) == grad_accum
                for mb in r_mbs:
                    assert len(mb) == mb_size

            # 2. Every 4-image group appearing in this step has ALL 4 members in this SAME optimizer step
            groups_in_step: dict[str, set[str]] = {}
            swaps_in_step: dict[str, set[str]] = {}
            for idx in p_full.global_indices:
                rec = records[idx]
                if "group_id" in rec and "swap_pair_id" not in rec:
                    groups_in_step.setdefault(rec["group_id"], set()).add(rec["mcq_answer"])
                if "swap_pair_id" in rec:
                    swaps_in_step.setdefault(rec["swap_pair_id"], set()).add(rec["swap_order"])

            for gid, ans_set in groups_in_step.items():
                assert ans_set == {"A", "B", "C", "D"}, f"Group {gid} split across steps! Got {ans_set}"

            for spid, ord_set in swaps_in_step.items():
                assert ord_set == {"AB", "BA"}, f"Swap pair {spid} split across steps! Got {ord_set}"

            # 3. With micro_batch_size >= 2, EVERY swap_pair_id lands in the SAME rank's SAME micro-batch!
            for r_mbs in p_full.rank_micro_batches:
                for mb in r_mbs:
                    mb_swaps: dict[str, list[str]] = {}
                    for idx in mb:
                        rec = records[idx]
                        if "swap_pair_id" in rec:
                            mb_swaps.setdefault(rec["swap_pair_id"], []).append(rec["swap_order"])
                    for spid, orders in mb_swaps.items():
                        assert sorted(orders) == ["AB", "BA"], (
                            f"Swap pair {spid} split across micro-batches: {orders}"
                        )

        # Check exact 50/25/19/6 ratios on global_batch=64
        if gbs == 64:
            for plan in plans_full:
                assert plan.bucket_counts == {"mcq": 32, "box": 16, "action": 12, "logical": 4}


def test_golden3b_swap_consistency_symmetry_and_dual_side_gradients() -> None:
    tok = ToyTokenizer()
    rec_ab = {
        "id": "pair0_AB",
        "task_bucket": "mcq",
        "swap_pair_id": "pair0",
        "swap_order": "AB",
        "mcq_answer": "A",
        "has_explanation": True,
        "prompt_ids": [tok.vocab["<bos>"], tok.vocab[" surface"]],
        "target_ids": tok("Answer: A because scratch")["input_ids"],
    }
    rec_ba = {
        "id": "pair0_BA",
        "task_bucket": "mcq",
        "swap_pair_id": "pair0",
        "swap_order": "BA",
        "mcq_answer": "B",
        "has_explanation": True,
        "prompt_ids": [tok.vocab["<bos>"], tok.vocab[" surface"]],
        "target_ids": tok("Answer: B because scratch")["input_ids"],
    }
    _, labels = _collate_toy_records([rec_ab, rec_ba])
    id_a, id_b = tok.vocab[" A"], tok.vocab[" B"]
    # Answer token is at label index 3 -> logit position 2
    ans_logit_pos = 2

    # Case 1: Perfectly symmetric AB/BA logits -> d1 == d2 -> L_swap == 0.0
    sym_logits = torch.zeros(2, labels.shape[1], tok.vocab_size, requires_grad=True)
    with torch.no_grad():
        sym_logits[0, ans_logit_pos, id_a] = 3.25
        sym_logits[0, ans_logit_pos, id_b] = -1.10
        # Swapped: z_A(BA) = z_B(AB), z_B(BA) = z_A(AB)
        sym_logits[1, ans_logit_pos, id_a] = -1.10
        sym_logits[1, ans_logit_pos, id_b] = 3.25

    loss_sym, info_sym = compute_swap_consistency_loss(
        sym_logits, labels, [rec_ab, rec_ba], tok, swap_weight=0.20, swap_beta=1.0
    )
    assert info_sym["num_pairs"] == 1
    assert float(loss_sym.item()) == pytest.approx(0.0, abs=1e-7)

    # Case 2: Asymmetric AB/BA logits -> exact SmoothL1 value & non-zero gradients to BOTH sides
    asym_logits = torch.zeros(2, labels.shape[1], tok.vocab_size, requires_grad=True)
    with torch.no_grad():
        asym_logits[0, ans_logit_pos, id_a] = 2.5
        asym_logits[0, ans_logit_pos, id_b] = 0.5  # d1 = 2.0
        asym_logits[1, ans_logit_pos, id_a] = 1.0
        asym_logits[1, ans_logit_pos, id_b] = 1.5  # d2 = 0.5 -> d1 - d2 = 1.5

    loss_asym, info_asym = compute_swap_consistency_loss(
        asym_logits, labels, [rec_ab, rec_ba], tok, swap_weight=0.20, swap_beta=1.0
    )
    expected = 0.20 * F.smooth_l1_loss(torch.tensor(1.5), torch.tensor(0.0), beta=1.0)
    assert torch.allclose(loss_asym, expected, atol=1e-6)

    loss_asym.backward()
    g = asym_logits.grad
    assert g is not None
    # Gradients MUST flow to BOTH AB (row 0) and BA (row 1) at choice A & B logits
    assert float(g[0, ans_logit_pos, id_a].item()) > 0.0
    assert float(g[0, ans_logit_pos, id_b].item()) < 0.0
    assert float(g[1, ans_logit_pos, id_b].item()) < 0.0
    assert float(g[1, ans_logit_pos, id_a].item()) > 0.0
    assert torch.allclose(g[0, ans_logit_pos, id_a], -g[0, ans_logit_pos, id_b], atol=1e-6)
    assert torch.allclose(g[0, ans_logit_pos, id_a], -g[1, ans_logit_pos, id_b], atol=1e-6)
    # Non-answer token positions receive strictly 0 gradient
    mask_other = torch.ones_like(g, dtype=torch.bool)
    mask_other[0, ans_logit_pos, id_a] = False
    mask_other[0, ans_logit_pos, id_b] = False
    mask_other[1, ans_logit_pos, id_a] = False
    mask_other[1, ans_logit_pos, id_b] = False
    assert float(g[mask_other].abs().max().item()) == 0.0

    # Case 3: Reserved 4-way permutation consistency interface (`perm4_weight > 0`)
    rec_p4_a = {
        **rec_ab,
        "swap_pair_id": "p4_0",
        "swap_perm": {"A": "C", "B": "A", "C": "D", "D": "B"},
    }
    rec_p4_b = {
        **rec_ba,
        "swap_pair_id": "p4_0",
        "swap_perm": {"A": "C", "B": "A", "C": "D", "D": "B"},
    }
    p4_logits = torch.randn(2, labels.shape[1], tok.vocab_size, requires_grad=True)
    loss_p4, info_p4 = compute_swap_consistency_loss(
        p4_logits, labels, [rec_p4_a, rec_p4_b], tok, swap_weight=0.20, perm4_weight=0.15
    )
    assert info_p4["num_perm4_pairs"] == 1
    assert float(loss_p4.item()) > 0.0
    loss_p4.backward()
    assert p4_logits.grad is not None and float(p4_logits.grad.abs().sum().item()) > 0.0


def test_golden3c_batched_per_sample_weights_and_non_mcq_anchor() -> None:
    tok = ToyTokenizer()
    recs = [
        # 0: MCQ with explanation -> answer token gets exact 35% of sample CE weight, others 65%
        {
            "id": "mcq_exp",
            "task_bucket": "mcq",
            "mcq_answer": "A",
            "has_explanation": True,
            "assistant_target": "Answer: A because scratch detected surface",
            "prompt_ids": [tok.vocab["<bos>"]],
            "target_ids": tok("Answer: A because scratch detected surface")["input_ids"],
        },
        # 1: Pure `Answer: B` MCQ prefixed with non-thinking `<think>\n\n</think>\n` (no `has_explanation` flag)
        {
            "id": "mcq_short",
            "task_bucket": "mcq",
            "mcq_answer": "B",
            "assistant_target": "<think>\n\n</think>\nAnswer: B",
            "prompt_ids": [tok.vocab["<bos>"]],
            "target_ids": tok("<think>\n\n</think>\nAnswer: B")["input_ids"],
        },
        # 2: Box with Verdict & BBox coordinates -> 2.5 weight
        {
            "id": "box_0",
            "task_bucket": "box",
            "assistant_target": "Analysis: clear\nVerdict: anomaly\nBBox: [10,20,30,40]",
            "prompt_ids": [tok.vocab["<bos>"]],
            "target_ids": tok("Analysis: clear\nVerdict: anomaly\nBBox: [10,20,30,40]")["input_ids"],
        },
        # 3: Action with Action type -> 3.0 and native <img> -> 4.0
        {
            "id": "act_0",
            "task_bucket": "action",
            "assistant_target": "Analysis: clear\nAction: <GEN_REPAIR><img>",
            "prompt_ids": [tok.vocab["<bos>"]],
            "target_ids": tok("Analysis: clear\nAction: <GEN_REPAIR><img>")["input_ids"],
        },
    ]

    _, labels = _collate_toy_records(recs)
    assert labels.shape[0] == 4  # True batch_size > 1!

    weights, ans_positions = build_v4_batch_token_weights(
        labels,
        tok,
        recs,
        mcq_answer_share=0.35,
        mcq_short_answer_weight=2.0,
        box_decision_weight=2.5,
        action_type_weight=3.0,
        img_token_weight=4.0,
        img_token_id=tok.img_token_id,
    )

    # 1. Verify MCQ-with-explanation exact 35% / 65% split
    pos_mcq0 = ans_positions[0]
    assert pos_mcq0 is not None
    w0 = weights[0, 1:]
    valid0 = labels[0, 1:] != -100
    ans_share = float(weights[0, pos_mcq0].item()) / float(w0[valid0].sum().item())
    assert ans_share == pytest.approx(0.35, abs=1e-6)

    # Verify per-sample weighted CE matches exact hand-computed formula
    torch.manual_seed(7)
    logits = torch.randn(4, labels.shape[1], tok.vocab_size, requires_grad=True)
    per_sample_ce, _ = compute_per_sample_weighted_ce(logits, labels, weights)
    ce0_all = F.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index=-100, reduction="none")
    ans_shift_idx = pos_mcq0 - 1
    other_mask = (labels[0, 1:] != -100)
    other_mask[ans_shift_idx] = False
    expected_ce0 = 0.35 * ce0_all[ans_shift_idx] + 0.65 * ce0_all[other_mask].mean()
    torch.testing.assert_close(per_sample_ce[0], expected_ce0, atol=1e-5, rtol=1e-5)

    # 2. Verify short MCQ sample is weighted & normalized independently of longer batch items
    pos_mcq1 = ans_positions[1]
    assert pos_mcq1 is not None
    assert float(weights[1, pos_mcq1].item()) == pytest.approx(2.0)

    # 3. Verify Box Verdict & BBox coordinates carry weight 2.5 while Analysis stays 1.0
    box_lbl = labels[2].tolist()
    for pos, tid in enumerate(box_lbl):
        if tid == -100:
            continue
        tok_s = tok.id_to_tok[tid]
        if tok_s in ("Verdict:", " anomaly", "BBox:", " [10,20,30,40]"):
            assert float(weights[2, pos].item()) == pytest.approx(2.5), f"Box token {tok_s!r} weight mismatch"
        elif tok_s in ("Analysis:", " clear"):
            assert float(weights[2, pos].item()) == pytest.approx(1.0), f"Non-decision token {tok_s!r} should be 1.0"

    # 4. Verify Action type carries weight 3.0 and native <img> carries weight 4.0
    act_lbl = labels[3].tolist()
    for pos, tid in enumerate(act_lbl):
        if tid == -100:
            continue
        tok_s = tok.id_to_tok[tid]
        if tok_s == "<img>":
            assert float(weights[3, pos].item()) == pytest.approx(4.0)
        elif tok_s in ("Action:", " <GEN_REPAIR>"):
            assert float(weights[3, pos].item()) == pytest.approx(3.0)
        elif tok_s in ("Analysis:", " clear"):
            assert float(weights[3, pos].item()) == pytest.approx(1.0)

    # 5. Verify `L_anchor` strictly excludes MCQ samples (mutating MCQ teacher logits has ZERO effect)
    teacher_a = torch.randn_like(logits).detach()
    teacher_b = teacher_a.clone()
    teacher_b[0] += 100.0  # mutate MCQ with explanation
    teacher_b[1] -= 100.0  # mutate short MCQ

    kl_a, _, n_elig_a = compute_non_mcq_anchor_kl_loss(logits, teacher_a, labels, recs)
    kl_b, _, n_elig_b = compute_non_mcq_anchor_kl_loss(logits, teacher_b, labels, recs)
    assert n_elig_a == 2 and n_elig_b == 2  # Only Box + Action; 0 MCQ!
    torch.testing.assert_close(kl_a, kl_b, atol=0.0, rtol=0.0)
    kl_a.backward()
    assert float(logits.grad[0].abs().max().item()) == 0.0
    assert float(logits.grad[1].abs().max().item()) == 0.0
    assert float(logits.grad[2].abs().sum().item()) > 0.0
    assert float(logits.grad[3].abs().sum().item()) > 0.0
