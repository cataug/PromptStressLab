"""Cohort adapter for the existing EXTENDED_V2 preparation."""

import itertools
import os
import sys
from collections import defaultdict

from shared import (
    CROSS,
    NAMES,
    NEW,
    OLD,
    ROOT,
    SETS,
    V2,
    H,
    N,
    P,
    check,
    fprint,
    key,
    lines,
    read,
    seed,
)


def bio(s, split, index, tokens, tags):
    check(len(tokens) == len(tags) > 0, "Invalid token/tag alignment")
    ents = []
    start = None
    label = None
    repairs = 0
    for i, t in enumerate([*tags, "O"]):
        if t != "O":
            check(isinstance(t, str) and t[:2] in ("B-", "I-"), f"Unexpected tag {t}")
        if start is not None and t != "I-" + label:
            ents.append(dict(start=start, end=i, type=label, text=" ".join(tokens[start:i])))
            start = None
        if t != "O" and start is None:
            start = i
            label = t[2:]
            repairs += t.startswith("I-")
    rid = f"{s.split('-')[-1]}:{split}:{int(index):07d}" if s in CROSS else f"finer:{split}:{index}"
    return dict(
        setting=s,
        source_split=split,
        record_id=rid,
        group_id=rid,
        input_text=" ".join(tokens),
        tokens=tokens,
        gold={"entities": ents, "relations": []},
        bio_repairs=repairs,
    )


def cross(s, split):
    domain = s.split("-")[-1]
    path = ROOT / "datasets_ext/crossner/ner_data" / domain / (split + ".txt")
    ts, ys = [], []
    i = 0
    with path.open(encoding="utf-8-sig") as f:
        for line in itertools.chain(f, [""]):
            if line.strip():
                parts = line.split()
                check(len(parts) == 2, f"Expected token + BIO tag in {path}: {line!r}")
                ts.append(parts[0])
                ys.append(parts[1])
            elif ts:
                r = bio(s, split, i, ts, ys)
                r["source_file"] = str(path.relative_to(ROOT))
                yield r
                i += 1
                ts, ys = [], []


def strat(rows, n, namespace):
    def order(r):
        return len(r["input_text"]), len(r["gold"]["entities"]), H(r["record_id"])

    a = sorted(rows, key=order)
    out = []
    for i in range(4):
        b = a[i * len(a) // 4 : (i + 1) * len(a) // 4]
        out += sorted(b, key=lambda r: H(f"42|{namespace}:{i}|{r['record_id']}"))[
            : n // 4 + (i < n % 4)
        ]
    check(len(out) == n, "Insufficient candidates " + namespace)
    return out


def visible(r):
    return fprint(r["input_text"])


def src_group(r):
    s = r["setting"]
    if s in CROSS or (s == "FiNER-139" and not r.get("filing_id")):
        return "content:" + visible(r)
    return str(r.get("filing_id") or r["group_id"])


def disjoint(r, rows):
    return all(src_group(r) != src_group(v) and visible(r) != visible(v) for v in rows)


def prepare_cuad(D, C, E, notes):
    # The train format repeats a question per answer. Merge all offsets before using it.
    raw = read(ROOT / "datasets_ext/cuad/train_separate_questions.json")["data"]
    merged = {}
    for d in raw:
        for p in d["paragraphs"]:
            h = H(p["context"])
            for q in p["qas"]:
                u = (d["title"], h, q["question"])
                v = merged.setdefault(u, {})
                for a in q["answers"]:
                    t = a["text"]
                    l = a["answer_start"]
                    check(p["context"][l : l + len(t)] == t, "CUAD offset mismatch")
                    v[l, t] = dict(text=t, start_char=l, end_char=l + len(t))

    def fix(r):
        k = (r["contract_title"], H(r["input_text"]), r["question"])
        check(k in merged, f"CUAD question missing {k}")
        r["gold"]["answers"] = list(merged[k].values())
        r["is_impossible"] = not r["gold"]["answers"]
        return k

    # Eliminate duplicate demonstrations created by train_separate_questions.
    def unique_demos():
        seen = set()
        held = {r["contract_title"] for r in C + E}
        held_text = {visible(r) for r in C + E}
        for r in D:
            k = fix(r)
            if k not in seen and k[0] not in held and visible(r) not in held_text:
                seen.add(k)
                yield r
        for d in sorted(raw, key=lambda v: len(v["paragraphs"][0]["context"])):
            if d["title"] in held:
                continue
            for para in d["paragraphs"]:
                text = para["context"]
                if fprint(text) in held_text:
                    continue
                for q in para["qas"]:
                    k = (d["title"], H(text), q["question"])
                    if k in seen or not merged[k]:
                        continue
                    seen.add(k)
                    yield dict(
                        setting="CUAD",
                        input_text=text,
                        record_id="cuad:demo:" + H(k)[:20],
                        group_id="cuad:" + H(k[0])[:20],
                        question=q["question"],
                        contract_title=k[0],
                        source_split="train",
                        gold={"answers": list(merged[k].values())},
                    )

    D[:] = list(itertools.islice(unique_demos(), 3))
    orig = list(C)
    C.clear()
    seen = set()
    ev_titles = {r["contract_title"] for r in E}
    ev_texts = {visible(r) for r in E}
    dm_titles = {r["contract_title"] for r in D}
    dm_texts = {visible(r) for r in D}
    for r in D:
        fix(r)

    def accept(r):
        k = fix(r)
        if (
            k not in seen
            and k[0] not in ev_titles | dm_titles
            and visible(r) not in ev_texts | dm_texts
        ):
            seen.add(k)
            C.append(r)

    for r in orig:
        accept(r)
    if len(C) < len(orig):
        for d in raw:
            if len(C) >= len(orig):
                break
            if d["title"] not in {r["contract_title"] for r in orig}:
                continue
            for p in d["paragraphs"]:
                for q in p["qas"]:
                    if len(C) >= len(orig):
                        break
                    rid = "cuad:merged:" + H([d["title"], H(p["context"]), q["question"]])[:20]
                    accept(
                        dict(
                            record_id=rid,
                            setting="CUAD",
                            source_split="train",
                            gold={},
                            input_text=p["context"],
                            group_id="cuad:" + H(d["title"])[:20],
                            question=q["question"],
                            contract_title=d["title"],
                            source_question_id=q["id"],
                        )
                    )
    check(len(C) == len(orig), "Could not replace a duplicate CUAD calibration question")
    notes["cuad_train_qas_regrouped"] = True
    notes["cuad_calibration_replacements"] = len(
        set(r["record_id"] for r in orig) - set(r["record_id"] for r in C)
    )
    for r in C + E + D:
        for a in r["gold"]["answers"]:
            check(
                r["input_text"][a["start_char"] : a["end_char"]] == a["text"],
                "Incorrect CUAD offset",
            )
    check(len({(r["group_id"], r["question"]) for r in E}) == len(E), "Duplicate CUAD test QA")


def finer(D, C, E, notes):
    root = ROOT / "datasets_ext/finer139"
    mapping = os.environ.get("FINER_GROUPS")
    groups = read(mapping) if mapping else {}
    notes["finer_cluster"] = (
        "filing" if mapping else "source row grouped by identical text; filing ID unavailable"
    )
    wanted = {r["record_id"]: r for r in D + C + E}
    check(len(wanted) == len(D + C + E), "duplicate FiNER ID")
    count = 0
    for split, rs in (("test", E), ("validation", C), ("train", D)):
        left = {r["record_id"] for r in rs}
        for v in lines(root / (split + ".jsonl")):
            rid = f"finer:{split}:{v['id']}"
            if rid not in left:
                continue
            r = wanted[rid]
            orig = bio("FiNER-139", split, v["id"], v["tokens"], v["ner_tags"])
            check(r["input_text"] == orig["input_text"], "FiNER source changed: " + rid)
            r.update(orig)
            if mapping:
                check(
                    str(v["id"]) in groups
                    and str(groups[str(v["id"])]).strip()
                    and groups[str(v["id"])] is not None,
                    "Missing FiNER filing " + rid,
                )
                r["filing_id"] = str(groups[str(v["id"])])
            left.remove(rid)
            count += 1
            if not left:
                break
        check(not left, f"FiNER missing {left}")
    check(count == len(wanted), "FiNER source count mismatch")
    # Keep evaluation fixed. If a text or filing crosses splits, refill from the same
    # source split only. No decision here can depend on an LLM prediction.
    for arr, split in [(C, "validation"), (D, "train")]:
        held = E if split == "validation" else E + C
        bad = [i for i, r in enumerate(arr) if not disjoint(r, held)]
        if not bad:
            continue
        notes["finer_replacements_" + split] = len(bad)
        for v in lines(root / (split + ".jsonl")):
            x = bio("FiNER-139", split, v["id"], v["tokens"], v["ner_tags"])
            if mapping:
                if not groups.get(str(v["id"])):
                    continue
                x["filing_id"] = str(groups[str(v["id"])])
            if split == "train" and (not x["gold"]["entities"] or len(x["input_text"]) > 5000):
                continue
            if disjoint(x, held + arr):
                arr[bad.pop(0)] = x
                if not bad:
                    break
        check(not bad, "Insufficient independent FiNER reserve")
    return count


def legacy(s, D, C, E, old):
    part = {"SciERC": "scierc", "EBM-NLP": "ebm_nlp", "SciER": "scier/sentence"}[s]
    demo = old["datasets"][s]
    ids = {str(i["record_id"]) for i in demo}
    train = ROOT / "data/normalized" / part / "train.jsonl"
    rows = {str(x["record_id"]): x for x in lines(train) if str(x["record_id"]) in ids}
    D.clear()
    for x in demo:
        r = rows[str(x["record_id"])]
        check(
            r["input_text"] == x["input_text"] and r.get("split", "train") == "train",
            "Legacy demo mismatch",
        )
        D.append(
            dict(
                x,
                setting=s,
                group_id=str(r.get("document_id", r["record_id"])),
                source_split="train",
            )
        )
    if s == "EBM-NLP":
        full = list(lines(train.parent / "test.jsonl"))
        ev = {str(r["record_id"]): r["input_text"] for r in full}
        check(all(ev[str(r["record_id"])] == r["input_text"] for r in E), "EBM subset mismatch")
        E[:] = [dict(r, setting=s, source_split="test", group_id=str(r["record_id"])) for r in full]
        if any(not disjoint(r, D + E) for r in C):
            need = len(C)
            C[:] = [r for r in C if disjoint(r, D + E)]
            for r in lines(train):
                if len(C) >= need:
                    break
                x = dict(r, setting=s, group_id=str(r["record_id"]), source_split="train")
                if disjoint(x, D + E + C):
                    C.append(x)
    return demo


def audit_v2():
    paths = V2 / "manifests"
    got = {}
    for s in SETS:
        for sp in ("evaluation", "calibration"):
            for r in lines(N / s / (sp + ".jsonl")):
                k = (s, sp, str(r["record_id"]))
                check(k not in got and r["setting"] == s, "Duplicate/wrong V2 record " + str(k))
                got[k] = H(r["input_text"])
    seen = set()
    for j in lines(paths / "experiment_jobs.jsonl"):
        k = (j["setting"], j["split"], str(j["record_id"]))
        check(
            got.get(k) == j["text_sha256"]
            and j["model_id"] in NAMES.values()
            and j["condition"] in P,
            "V2 job mismatch " + str(k),
        )
        seq = (k, j["model_id"], j["condition"])
        check(seq not in seen, "Duplicate V2 model/condition")
        seen.add(seq)
    check(len(seen) == 18 * len(got), "V2 core grid incomplete")
    return len(seen)


def cohort():
    sys.path.insert(0, str(ROOT / "scripts"))
    import psl_common as oldcode

    notes = {"previous_jobs": audit_v2()}
    allschemas = read(V2 / "manifests/task_schemas.json")
    old = read(ROOT / "manifests/demo_manifest.json")
    records = []
    specs = {}
    deltas = []
    for s in SETS:
        D, C, E = [
            list(lines(N / s / (sp + ".jsonl"))) for sp in ("demos", "calibration", "evaluation")
        ]
        before = [{(str(r["record_id"]), H(r["input_text"])) for r in rs} for rs in (D, C, E)]
        spec = dict(allschemas[s])
        if s in OLD:
            legacy(s, D, C, E, old)
            spec = {
                "entity_types": oldcode.DATASET_SPECS[s]["entity_types"],
                "relation_types": old["relation_types"][s],
            }
            for r in C + E:
                gold = oldcode.compact_gold(r)
                for k in ("entities", "relations"):
                    check(
                        len(gold[k]) == len(r["gold"].get(k, [])),
                        f"Missing legacy gold {r['record_id']} {k}",
                    )
                r["gold"] = gold
        elif s in CROSS:
            tr, dev, te = [list(cross(s, x)) for x in ("train", "dev", "test")]
            spec["entity_types"] = sorted({e["type"] for r in tr for e in r["gold"]["entities"]})
            E = strat(te, 100, s + ":evaluation")
            held = {visible(r) for r in E}
            C = strat([r for r in dev if visible(r) not in held], 30, s + ":calibration")
            held.update(visible(r) for r in C)
            candidates = sorted(
                [r for r in tr if visible(r) not in held and r["gold"]["entities"]],
                key=lambda r: (len(r["input_text"]), H("42|" + s + ":demo|" + r["record_id"])),
            )
            D = candidates[:3]
            notes[s] = dict(
                train=len(tr),
                dev=len(dev),
                test=len(te),
                hash_tokens=sum(t == "#" for r in dev + te for t in r["tokens"]),
            )
        elif s == "FiNER-139":
            finer(D, C, E, notes)
            check(len(spec["entity_types"]) > 0, "Empty FiNER schema")
        elif s == "CUAD":
            prepare_cuad(D, C, E, notes)
        elif s == "DocRED":
            spec["rel_info"] = read(ROOT / "datasets_ext/docred/rel_info.json")
            check(set(spec["relation_types"]) == set(spec["rel_info"]), "DocRED label map changed")
            for r in C + E + D:
                check(
                    r["source_split"] == ("train_annotated" if r in D else "dev"),
                    "Unlabelled DocRED split",
                )
                r["clusters"] = r["gold"].pop("entity_clusters")
                ids = {c["id"] for c in r["clusters"]}
                for e in r["gold"]["relations"]:
                    check(
                        e["head"] in ids and e["tail"] in ids and e["type"] in spec["rel_info"],
                        "Bad DocRED triple",
                    )
                    e.pop("evidence", None)
        for sp, arr, prev in zip(("demos", "calibration", "evaluation"), (D, C, E), before):
            after = {(str(r["record_id"]), H(r["input_text"])) for r in arr}
            for lab, changed in (("removed", prev - after), ("added", after - prev)):
                for rid, h in sorted(changed):
                    deltas.append(
                        dict(setting=s, split=sp, action=lab, record_id=rid, text_sha256=h)
                    )
            check(len(after) == len(arr), f"Duplicate record {s}/{sp}")
        for a, b in ((D, C), (C, E), (D, E)):
            for func in (src_group, visible):
                overlap = set(map(func, a)) & set(map(func, b))
                check(not overlap, f"Leakage {s}: {list(overlap)[:3]} between partitions")
        check(
            len(D) == 3
            and len(C) == (10 if s == "SciER" else 30)
            and len(E) == {"EBM-NLP": 191, "SciER": 16}.get(s, 100),
            f"Unexpected cohort {s} {len(D)}/{len(C)}/{len(E)}",
        )
        for r in D:
            check(r["source_split"] in ("train", "train_annotated"), "Non-training demo " + s)
        if s in CROSS or s == "FiNER-139":
            unseen = sorted(
                {e["type"] for r in E + C for e in r["gold"]["entities"]}
                - set(spec["entity_types"])
            )
            notes.setdefault("unseen_types", {})[s] = unseen
        # No record-local type inventory (possibly derived from gold) is used as a prompt schema.
        specs[s] = {"spec": spec, "demos": D}
        ab = set()
        if s in NEW:
            ordered = sorted(E, key=lambda r: seed("ablation", s, r["record_id"]))
            # Prefer independent clusters, then replenish from the remaining rows.
            grouped = {}
            for r in ordered:
                grouped.setdefault(src_group(r), r["record_id"])
            ab = set(
                list(dict.fromkeys([*grouped.values(), *[r["record_id"] for r in ordered]]))[:20]
            )
        for sp, arr in (("evaluation", E), ("calibration", C)):
            for r in arr:
                rid = str(r["record_id"])
                check(r["input_text"].strip(), f"Empty input {rid}")
                r.update(
                    k=key(s, sp, rid),
                    grp=src_group(r),
                    record_id=rid,
                    ablation=(sp == "evaluation" and rid in ab),
                    partition=sp,
                )
                records.append(r)
        print(f"[cohort] {s:21} eval={len(E)} cal={len(C)} ablation={len(ab)}")
    notes["duplicates_across_settings"] = []
    text_sets = defaultdict(set)
    for r in records:
        text_sets[visible(r)].add((r["setting"], r["partition"]))
    for h, v in text_sets.items():
        if len(v) > 1:
            notes["duplicates_across_settings"].append([h, sorted(v)])
    # Filter overlaps across settings from the source calibration pool during transfer.
    return records, specs, notes, deltas
