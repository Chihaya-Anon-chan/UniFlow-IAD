"""Matched visual inputs across box requests and both binary choice orders."""

from collections import Counter
from iadu.eval.open_bench import parse_mcq_choice
from tools.eval_v3_source_dev import (
    assert_strict_v3_source_dev_record,
    extract_bboxes,
    rasterized_union_iou,
    strip_action_tags,
    strip_think_tags,
)


def make_probes(rows):
    probes = []
    for r in rows:
        if r["axis"] != "multibox_grounding":
            continue
        assert_strict_v3_source_dev_record(r)
        src = r["model_input"]
        if not src["has_reference"] or src["user_turns"][0].count("<image>") != 2:
            raise ValueError("expected a reference and a query")
        label = r["ground_truth"]["is_anomaly"]
        question = (
            "Image-1 (Normal Reference): <image>\nImage-2 (Query Sample): <image>\n"
            "Does the query sample show any anomaly compared with the normal reference?"
        )
        for slot in ("A", "B"):
            opts = {k: "Yes." if k == slot else "No." for k in "AB"}
            text = (
                question
                + f"\nA. {opts['A']}\nB. {opts['B']}\nReply in the format 'Answer: <LETTER>'."
            )
            probes.append(
                dict(
                    r,
                    id=f"matched_{slot}_{r['id']}",
                    axis="fine_grained_mcq",
                    sub_axis="matched_detection",
                    matched_parent=r["id"],
                    model_input=dict(src, user_turns=[text]),
                    ground_truth=dict(
                        mcq_options=opts,
                        mcq_answer=slot if label else ("B" if slot == "A" else "A"),
                        mcq_axis="matched_detection",
                        is_anomaly=label,
                    ),
                )
            )
    return probes


def matched_metrics(rows, predictions):
    ps = {r["id"]: r["assistant_turns"][0] for r in predictions}
    by_id = {r["id"]: r for r in rows}
    probes = make_probes(rows)
    if {r["id"] for r in rows if r["sub_axis"] == "matched_detection"} != {
        r["id"] for r in probes
    }:
        raise ValueError("incomplete matched detection set")
    tally = Counter()
    for a, b in zip(probes[::2], probes[1::2]):
        parent = by_id[a["matched_parent"]]
        anomalous = parent["ground_truth"]["is_anomaly"]
        replies = []
        for item in (a, b):
            rid = item["id"]
            if by_id[rid] != item:
                raise ValueError(f"mismatched probe or changed reference: {rid}")
            opts = item["ground_truth"]["mcq_options"]
            letter = parse_mcq_choice(strip_think_tags(ps[rid]), options=opts)
            replies.append(opts.get(letter))
        answer = (
            "unparsed"
            if None in replies
            else "order_sensitive"
            if replies[0] != replies[1]
            else "yes"
            if replies[0] == "Yes."
            else "no"
        )
        text = strip_action_tags(strip_think_tags(ps[parent["id"]]))
        boxes = extract_bboxes(text)
        if anomalous:
            if not parent["ground_truth"]["gt_boxes_norm"]:
                raise ValueError("missing positive box")
            hit = (
                boxes
                and rasterized_union_iou(boxes, parent["ground_truth"]["gt_boxes_norm"])
                >= 0.5
            )
            location = "anomaly_hit" if hit else "anomaly_miss"
        else:
            location = "normal_box" if boxes else "normal_clean"
        tally[location + "__" + answer] += 1
    return dict(sorted(tally.items()))
