#!/usr/bin/env python3
"""CPU-first recovery of RQ_RUN_1. Original database is opened read-only.

audit: create a separately named repaired evaluation database, no generation/no model forward.
status: show remaining teacher-forced cells, not generations.
rescore: only missing likelihood cells for modified target token sequences (GPU optional).
report: rebuild RQ1-RQ4 from the recovered database once scores are complete.
probe: bounded, isolated comparison of corrected stopping versus the previously saved outputs.
"""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

EOS_NAMES = {"<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "</s>"}
FAIL = (ValueError, TypeError, KeyError, OverflowError, RecursionError)
SCHEMA_MARKER = re.compile(r"(?im)^(?:Return JSON matching this schema|Schema)\s*:\s*")
PROBE_MARKER = "PSL_ASSISTANT_TERMINATOR_PROBE_XY97"


def eos_set(value):
    if value is None:
        return set()
    if isinstance(value, int):
        return {value}
    if isinstance(value, (tuple, list)) and all(type(i) is int for i in value):
        return set(value)
    raise ValueError(f"Unrecognized EOS configuration: {value!r}")


def stop_ids(tok, path):
    """Use checkpoint EOS plus demonstrable assistant turn boundary in the actual template."""
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    genpath = path / "generation_config.json"
    gen = json.loads(genpath.read_text()) if genpath.exists() else {}
    ids = (eos_set(gen.get("eos_token_id"))
           or eos_set(config.get("text_config", {}).get("eos_token_id"))
           or eos_set(config.get("eos_token_id")))
    checkpoint = sorted(ids)
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    turn = []
    try:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": "Return one JSON object."},
             {"role": "assistant", "content": PROBE_MARKER}],
            tokenize=False, add_generation_prompt=False,
        )
        if rendered.count(PROBE_MARKER) == 1:
            tail = rendered.split(PROBE_MARKER, 1)[1].lstrip()
            for name in sorted(EOS_NAMES & set(tok.all_special_tokens)):
                if tail.startswith(name):
                    seq = tok.encode(name, add_special_tokens=False)
                    if len(seq) == 1:
                        ids.add(seq[0])
                        turn.append({"token": name, "id": seq[0]})
    except Exception as exc:
        # Some templates reject the synthetic two-turn conversation. Explicit EOS remains authoritative.
        turn.append({"template_probe_unavailable": type(exc).__name__})
    if not ids:
        raise ValueError(f"No verified end token: {path}")
    return ids, {"tokenizer_eos": tok.eos_token_id, "checkpoint_eos": checkpoint,
                 "template_end": turn, "effective_eos": sorted(ids),
                 "tokens": {str(i): tok.convert_ids_to_tokens(i) for i in sorted(ids)}}


def first_turn(ids, stops):
    for i, t in enumerate(ids):
        if t in stops:
            return ids[:i], i, t
    return ids, None, None


def strict_json(text):
    def pairs(xs):
        if len(dict(xs)) != len(xs):
            raise ValueError("duplicate key")
        return dict(xs)
    def reject(k):
        raise ValueError(k)
    return json.JSONDecoder(object_pairs_hook=pairs, parse_constant=reject)


def unpack_wrappers(raw):
    """Do not close incomplete JSON or select among different candidate objects."""
    dec = strict_json(raw)
    text = raw.strip()
    try:
        return dec.decode(text), "literal"
    except FAIL:
        pass
    rules = []
    think = re.match(r"(?is)^<think>(.*?)</think>\s*", text)
    if think:
        if "<think>" in think.group(1).lower():
            raise ValueError("nested reasoning wrapper")
        text = text[think.end():].strip()
        rules.append("closed_think")
    elif re.match(r"(?i)^<think>", text):
        raise ValueError("unclosed reasoning wrapper")
    # Full fenced block or conventional answer label. Do not recover unfinished fencing
    # unless the enclosed complete JSON is unambiguous in the next check.
    fence = re.fullmatch(r"(?is)```(?:json)?[ \t]*\r?\n?(.*?)\s*```", text)
    if fence:
        text = fence.group(1).strip()
        rules.append("markdown")
    label = re.match(r"(?i)^(?:final answer|answer|output|json)\s*:\s*", text)
    if label:
        text = text[label.end():].strip()
        rules.append("answer_label")
    try:
        return dec.decode(text), "+".join(rules) or "literal"
    except FAIL:
        pass
    # Exactly one complete top-level JSON object, with no other structural delimiters.
    # This explicitly rejects arrays, competing objects, duplicate keys and partial objects.
    i = text.find("{")
    if i < 0 or any(c in text[:i] for c in "{}[]"):
        raise ValueError("no unambiguous complete object")
    obj, end = dec.raw_decode(text, i)
    if any(c in text[end:] for c in "{}[]"):
        raise ValueError("multiple or incomplete objects")
    if not isinstance(obj, dict):
        raise ValueError("object required")
    rules.append("single_object_with_surrounding_text")
    return obj, "+".join(rules)


def declared_layout(prompt):
    """Inspect an actual frozen prompt's JSON prototype, never the gold labels."""
    dec = strict_json(prompt)
    found = []
    for m in SCHEMA_MARKER.finditer(prompt):
        try:
            val, _ = dec.raw_decode(prompt, m.end())
        except FAIL:
            continue
        if isinstance(val, dict) and set(val) <= {"entities", "relations", "answers"}:
            found.append(val)
    if not found or any(v != found[0] for v in found):
        return None
    return found[0]


def match_key(keys, synonyms):
    hits = set(keys) & set(synonyms)
    if len(hits) != 1:
        raise ValueError("ambiguous or missing key")
    return next(iter(hits))


def adapt_declared(obj, layout, setting, spec):
    """Only field renamings explicitly supported by the supplied JSON prototype."""
    if not isinstance(layout, dict) or not isinstance(obj, dict) or set(obj) != set(layout):
        raise ValueError("no exact declared schema adapter")
    if setting not in {"SciERC", "SciER", "EBM-NLP"}:
        raise ValueError("no adapter for this task")
    canonical = {}
    aliases = {
        "entities": {"text": ("text", "entity", "mention", "span"),
                     "type": ("type", "label", "entity_type")},
        "relations": {"head": ("head", "head_text", "source", "subject"),
                      "tail": ("tail", "tail_text", "target", "object"),
                      "type": ("type", "label", "relation", "relation_type", "predicate")},
    }
    for key, items in obj.items():
        proto = layout[key]
        if key not in aliases or not isinstance(items, list):
            raise ValueError("unexpected declared field")
        if not items:
            canonical[key] = []
            continue
        if not isinstance(proto, list) or not proto or not isinstance(proto[0], dict):
            raise ValueError("no declared element structure")
        wanted = {k: match_key(proto[0], names) for k, names in aliases[key].items()}
        if set(wanted.values()) != set(proto[0]):
            raise ValueError("prototype includes extra fields")
        out = []
        for v in items:
            if not isinstance(v, dict) or set(v) != set(proto[0]):
                raise ValueError("answer diverges from declared field set")
            out.append({a: v[b] for a, b in wanted.items()})
        canonical[key] = out
    # Only for a task whose prompt explicitly omits relation extraction.
    if setting == "EBM-NLP" and not spec["relation_types"] and set(canonical) == {"entities"}:
        canonical["relations"] = []
    return canonical


def validity(metrics, record, raw, spec):
    try:
        obj = metrics.strict(raw)
    except FAIL as ex:
        return 0, 0, "json", None
    try:
        metrics.schema(record, obj, spec)
    except FAIL as ex:
        return 1, 0, "schema " + str(ex), None
    return 1, 1, "", obj


def recover_payload(metrics, record, raw, prompt, spec):
    j, valid, err, obj = validity(metrics, record, raw, spec)
    if valid:
        return raw, "literal", j, valid, err
    try:
        x, rule = unpack_wrappers(raw)
    except FAIL:
        return raw, "unresolved", j, 0, err
    try:
        metrics.schema(record, x, spec)
    except FAIL:
        try:
            x = adapt_declared(x, declared_layout(prompt), record["setting"], spec)
            metrics.schema(record, x, spec)
            rule += "+declared_keys"
        except FAIL:
            return raw, "unresolved", j, 0, err
    canonical = json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return canonical, rule, 1, 1, ""


def readonly(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=120)
    db.row_factory = sqlite3.Row
    db.execute("pragma query_only=ON")
    return db


def summary_table(rows, groups, filename, shared):
    buckets = collections.defaultdict(list)
    for row in rows:
        buckets[tuple(row[g] for g in groups)].append(row)
    result = []
    for key, rs in sorted(buckets.items()):
        r = dict(zip(groups, key))
        r["n"] = len(rs)
        for col in ("old_valid", "first_turn_strict_valid", "new_valid", "old_json", "new_json",
                    "old_limit", "new_limit", "trimmed", "wrapper_or_adapter"):
            r[col] = sum(v[col] for v in rs)
        r["old_valid_rate"] = r["old_valid"] / len(rs)
        r["new_valid_rate"] = r["new_valid"] / len(rs)
        r["tokens_removed"] = sum(v["old_tokens"] - v["new_tokens"] for v in rs)
        result.append(r)
    shared.table(filename, result)
    return result


AUDIT_SCHEMA = """
create table recovery_meta(info text not null);
create table recovery_pred(
 id text primary key references jobs(id), old_raw_sha text not null, old_ids_sha text not null,
 first_turn_raw text not null, old_stop text not null, eos_id integer, old_n integer, new_n integer,
 rule text not null, old_valid integer, first_turn_strict_valid integer, new_valid integer,
 old_failure text, new_failure text);
create table recovery_ll_removed(
 m text, k text, w integer, src text, tgt text, old_n integer, old_total real, old_seconds real,
 primary key(m,k,w,src,tgt));
"""


def recover_database(srcdb, destdb, out, shared, metrics, tokenizers, stops, cfg, specs):
    """Copy, trim only proven end tokens, separately record extraction normalization."""
    srcdb.backup(destdb)
    destdb.executescript(AUDIT_SCHEMA)
    rows = []
    changed_targets = []
    failures = collections.Counter()
    examples = collections.defaultdict(list)
    prompt_examples = {}
    for model in shared.LLMS:
        tok = tokenizers[model]
        q = srcdb.execute("""select j.id,j.k,j.c,j.w,j.budget,j.prompt,p.ids,p.raw,p.stop,p.origin,
                                   r.s,r.split,r.rid,r.body
                            from jobs j join pred p using(id) join records r using(k)
                            where j.m=? order by r.s,r.split,j.k,j.w,j.c""", (model,))
        print("[CPU]", model, flush=True)
        for i, row in enumerate(q, 1):
            r = shared.unpack(row["body"])
            prompt = shared.unpack(row["prompt"])
            spec = specs[row["s"]]["spec"]
            orig = shared.unpack(row["ids"])
            original_raw = row["raw"]
            assert tok.decode(orig, skip_special_tokens=True).strip() == original_raw, (
                f"Stored IDs do not decode to saved output: {row['id']}. Nothing published.")
            assert len(orig) <= row["budget"]
            ids, pos, end_id = first_turn(orig, stops[model])
            first_raw = tok.decode(ids, skip_special_tokens=True).strip()
            new_stop = "eos" if pos is not None else row["stop"]
            oldj, oldv, olderr, _ = validity(metrics, r, original_raw, spec)
            _, strictv, _, _ = validity(metrics, r, first_raw, spec)
            payload, rule, newj, newv, newerr = recover_payload(metrics, r, first_raw, prompt, spec)
            trimmed = len(ids) != len(orig)
            if trimmed and row["c"] in shared.P:
                changed_targets.append((model, row["k"], row["w"], row["c"]))
            if trimmed or payload != original_raw or new_stop != row["stop"]:
                destdb.execute("update pred set raw=?,ids=?,stop=? where id=?",
                               (payload, shared.pack(ids), new_stop, row["id"]))
            destdb.execute("insert into recovery_pred values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (row["id"], shared.H(original_raw), shared.H(orig), first_raw, row["stop"],
                 end_id, len(orig), len(ids), rule, oldv, strictv, newv, olderr, newerr))
            entry = dict(id=row["id"], model=model, setting=row["s"], split=row["split"],
                         condition=row["c"], record_id=row["rid"], window=row["w"],
                         old_tokens=len(orig), new_tokens=len(ids), end_id=end_id,
                         old_limit=int(row["stop"]=="limit"), new_limit=int(new_stop=="limit"),
                         trimmed=int(trimmed), old_json=oldj, new_json=newj,
                         old_valid=oldv, first_turn_strict_valid=strictv, new_valid=newv,
                         wrapper_or_adapter=int(newv and rule!="literal"), rule=rule,
                         old_failure=olderr, new_failure=newerr)
            rows.append(entry)
            if not newv:
                failures[model, row["s"], newerr] += 1
            key = model, row["s"], ("trimmed" if trimmed else "wrapper" if newv and not oldv else "unresolved" if not newv else "unchanged")
            if len(examples[key]) < 2:
                examples[key].append(dict(**entry, original_raw=original_raw[:6000],
                    first_turn=first_raw[:6000], parsed_view=payload[:6000],
                    special_token_view=tok.decode(orig, skip_special_tokens=False)[:6000],
                    last_tokens=orig[-32:]))
            pkey = (row["s"], row["c"])
            if pkey not in prompt_examples:
                head = SCHEMA_MARKER.search(prompt)
                prompt_examples[pkey] = dict(setting=row["s"], condition=row["c"],
                     declared_layout=declared_layout(prompt),
                     schema_excerpt=prompt[head.start():head.start()+1400] if head else prompt[:1400])
            if i % 1000 == 0:
                print("[CPU]", model, i, flush=True)
        destdb.commit()

    # Each changed response affects all scheduled prompts scoring that target, regardless
    # of whether its JSON was valid. Preserve the previous likelihood rows as evidence.
    destdb.execute("create temp table changed_targets(m,k,w,tgt,primary key(m,k,w,tgt))")
    destdb.executemany("insert into changed_targets values(?,?,?,?)", changed_targets)
    destdb.execute("""insert into recovery_ll_removed
      select l.m,l.k,l.w,l.src,l.tgt,l.n,l.total,l.seconds from ll l
      join changed_targets t using(m,k,w,tgt)""")
    destdb.execute("""delete from ll where exists(select 1 from changed_targets t
      where ll.m=t.m and ll.k=t.k and ll.w=t.w and ll.tgt=t.tgt)""")
    removed = destdb.execute("select count(*) from recovery_ll_removed").fetchone()[0]
    # The original code already deduplicates equal targets in a window during rescore.
    # Restore additional cells for which an EXACT old target token sequence under
    # the identical source prompt is known. No approximate suffix subtraction.
    restores = []
    groups = destdb.execute("select distinct m,k,w from changed_targets").fetchall()
    for m,k,w in groups:
        q = srcdb.execute("""select c,p.ids from jobs j join pred p using(id)
                             where m=? and k=? and w=? and c like 'P%'""",(m,k,w))
        oldans = {c:tuple(shared.unpack(b)) for c,b in q}
        q = destdb.execute("""select c,p.ids from jobs j join pred p using(id)
                             where m=? and k=? and w=? and c like 'P%'""",(m,k,w))
        newans = {c:tuple(shared.unpack(b)) for c,b in q}
        cache = {}
        for a,b,n,total in srcdb.execute("select src,tgt,n,total from ll where m=? and k=? and w=?",(m,k,w)):
            if n==len(oldans[b]):
                cache[a,oldans[b]] = total
        for a,b in destdb.execute("select src,tgt from recovery_ll_removed where m=? and k=? and w=?",(m,k,w)):
            target=newans[b]
            if not target or (a,target) in cache:
                restores.append((m,k,w,a,b,len(target),cache.get((a,target)),0.))
    destdb.executemany("insert into ll values(?,?,?,?,?,?,?,?)", restores)
    destdb.commit()
    assert destdb.execute("pragma integrity_check").fetchone()[0]=="ok"
    # Check every retained likelihood cell's target token count against corrected IDs.
    new_lengths={(r["model"],r["id"]):r["new_tokens"] for r in rows}
    for model,uid,n in destdb.execute("""select l.m,j.id,l.n from ll l join jobs j
                          on l.m=j.m and l.k=j.k and l.w=j.w and l.tgt=j.c"""):
        assert new_lengths[model,uid]==n
    summary_table(rows, ("setting","model","split","condition"), out/"WINDOW_VALIDITY.csv",shared)
    overall=summary_table(rows, ("model","setting","split"),out/"WINDOW_SUMMARY.csv",shared)
    shared.table(out/"ALL_WINDOWS.csv",rows)
    shared.table(out/"REMAINING_FAILURES.csv",[
        dict(model=m,setting=s,failure=f,n=n) for (m,s,f),n in failures.most_common()],
        ["model","setting","failure","n"])
    shared.jsonl(out/"EXAMPLES.jsonl",(v for vs in examples.values() for v in vs))
    shared.jsonl(out/"FROZEN_SCHEMA_EXAMPLES.jsonl",prompt_examples.values())
    missing_counts=[dict(r) for r in destdb.execute("""select l.m as model,count(*) as missing_cells,
        sum(v.new_n) as target_tokens from recovery_ll_removed l
        join jobs j on l.m=j.m and l.k=j.k and l.w=j.w and l.tgt=j.c
        join recovery_pred v on j.id=v.id
        left join ll x on x.m=l.m and x.k=l.k and x.w=l.w and x.src=l.src and x.tgt=l.tgt
        where x.m is null group by l.m order by l.m""")]
    shared.table(out/"LL_REMAINING.csv",missing_counts,["model","missing_cells","target_tokens"])
    original_ll=srcdb.execute("select count(*) from ll").fetchone()[0]
    retained=destdb.execute("select count(*) from ll").fetchone()[0]
    info=dict(original_predictions=len(rows),new_generations=0,changed_response_tokens=sum(v["trimmed"] for v in rows),
         old_valid_windows=sum(v["old_valid"] for v in rows),new_valid_windows=sum(v["new_valid"] for v in rows),
         strict_valid_first_turn_windows=sum(v["first_turn_strict_valid"] for v in rows),
         original_likelihood=original_ll,invalidated_likelihood=removed,
         exact_reused_or_empty=len(restores),retained_likelihood=retained,missing_likelihood=original_ll-retained,
         changed_main_targets=len(changed_targets),likelihood_remaining_by_model=missing_counts,policy="checkpoint EOS and explicit assistant turn terminator; literal or unambiguous complete JSON; only prompt-declared legacy key aliases; no gold used")
    return info


def compare_quality(srcdb, destdb, specs, out, shared, metrics):
    import pandas as pd
    print("[CPU] reevaluating original and recovered logical outputs",flush=True)
    old, _, _ = metrics.measure(srcdb, specs)
    new, _, _ = metrics.measure(destdb, specs)
    cols=["k","setting","split","model","condition","valid","json_valid","quality","partial","relation_f1","truncated"]
    a,b=(pd.DataFrame(v).reindex(columns=cols) for v in (old,new))
    keys=cols[:5]
    paired=a.merge(b,on=keys,suffixes=("_old","_new"),validate="one_to_one")
    assert len(paired)==len(a)==len(b)
    strict=pd.read_sql_query("""select j.k,j.m model,j.c condition,min(v.first_turn_strict_valid) strict_first_turn,
                                sum(case when v.rule!='literal' and v.new_valid=1 then 1 else 0 end) adapted_windows
                                from jobs j join recovery_pred v using(id) group by j.k,j.m,j.c""",destdb)
    paired=paired.merge(strict,on=["k","model","condition"],validate="one_to_one")
    paired.to_csv(out/"LOGICAL_PAIRED.csv",index=False)
    main=paired[paired.condition.isin(shared.P)]
    ev=main[main.split=="evaluation"]
    groups=["setting","model","condition"]
    measures=["valid","json_valid","quality","partial","relation_f1","truncated"]
    agg={c+"_"+v:(c+"_"+v,"mean") for c in measures for v in ("old","new")}
    agg["strict_first_turn"]=("strict_first_turn","mean")
    agg["adapted_windows"]=("adapted_windows","sum")
    t=ev.groupby(groups).agg(n=("k","size"),**agg).reset_index()
    t.to_csv(out/"MAIN_QUALITY.csv",index=False)
    piv=ev.groupby(["setting","model"]).agg(n=("k","size"),**agg).reset_index()
    piv.to_csv(out/"MAIN_BY_MODEL_DATASET.csv",index=False)
    v=ev.pivot(index=["setting","model","k"],columns="condition",values=["valid_old","valid_new"])
    support=[]
    for (s,m),g in v.groupby(level=[0,1]):
        row=dict(setting=s,model=m,documents=len(g))
        for tag in ("old","new"):
            z=g["valid_"+tag]
            row["all6_"+tag]=int(z[list(shared.P)].prod(axis=1).sum())
            row["adjacent_valid_"+tag]=int(sum((z[a]*z[b]).sum() for a,b in shared.ADJ))
            row["adjacent_total"]=5*len(g)
        support.append(row)
    shared.table(out/"PAIRED_SUPPORT.csv",support)
    print("\nMAIN EVALUATION — per model and dataset (P1–P6)",flush=True)
    print(piv[["setting","model","n","valid_old","strict_first_turn","valid_new","quality_old","quality_new",
               "truncated_old","truncated_new"]].to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    print("\nPAIRED VALID SUPPORT",flush=True)
    print(pd.DataFrame(support).to_string(index=False))
    return dict(logical_outputs=len(paired),evaluation_outputs=len(ev),
                old_valid_eval=int(ev.valid_old.sum()),new_valid_eval=int(ev.valid_new.sum()),
                strict_first_turn_valid_eval=int(ev.strict_first_turn.sum()),
                old_mean_quality=float(ev.quality_old.mean()),new_mean_quality=float(ev.quality_new.mean()),
                all6_old=int(sum(r["all6_old"] for r in support)),all6_new=int(sum(r["all6_new"] for r in support)))


def setup(args):
    root=Path(args.root).expanduser().resolve()
    src=Path(args.source).resolve() if args.source else root/"EXTENDED_V2/RQ_RUN_1"
    dst=Path(args.dest).resolve() if args.dest else root/"EXTENDED_V2/RQ_RUN_1_RECOVERED"
    eng=Path(args.engine).resolve() if args.engine else root/"EXTENDED_V2/engine_fast_5883c18ac453"
    if src==dst or src in dst.parents or dst in src.parents:
        raise ValueError("Source and recovery directory must be separate siblings")
    if not (eng/"main.py").is_file():
        raise FileNotFoundError(f"Original installed engine missing: {eng}")
    os.environ["ROOT"]=str(root)
    os.environ["RUN"]=str(src)
    sys.path.insert(0,str(eng))
    return src,dst,eng


def audit(args,src,dst,eng):
    import shared, metrics
    from templates import tokenizer
    if dst.exists():
        p=dst/"RECOVERY/RECOVERY_SUMMARY.json"
        if p.is_file():
            print(p.read_text())
            print("[already prepared]",dst)
            return
        raise FileExistsError(f"Recovery directory already exists and is not complete: {dst}")
    dst.parent.mkdir(parents=True,exist_ok=True)
    # A stable snapshot of the completed run. All changes happen in a new staging dir.
    with readonly(src/"run.sqlite") as db:
        cfg=shared.verify(db,shared.LLMS)
        assert shared.status(db),"The source run is incomplete. Do not recover a live generation run."
        schema_file=src/"manifests/training_demos_and_schemas.json"
        assert shared.fh(schema_file)==cfg["schemas_sha256"]
        specs=shared.read(schema_file)
        assert db.execute("select count(*) from pred where origin like 'legacy%'").fetchone()[0]==0, (
            "This recovery requires native saved output token IDs, not retokenized historical text.")
        src_sha=shared.fh(src/"run.sqlite")
        tokenizers,stops,metadata={},{},{}
        for m in shared.LLMS:
            path=Path(cfg["models"][m]["path"])
            tokenizers[m]=tokenizer(path)
            stops[m],metadata[m]=stop_ids(tokenizers[m],path)
            print("[EOS]",m,json.dumps(metadata[m],ensure_ascii=False),flush=True)
        stage=Path(tempfile.mkdtemp(prefix=dst.name+".staging-",dir=dst.parent))
        try:
            out=stage/"RECOVERY"
            out.mkdir()
            shutil.copytree(src/"manifests",stage/"manifests")
            with shared.conn(stage/"run.sqlite") as work:
                info=recover_database(db,work,out,shared,metrics,tokenizers,stops,cfg,specs)
                info.update(compare_quality(db,work,specs,out,shared,metrics))
                info.update(source=str(src),source_db_sha256=src_sha,source_engine=str(eng),
                    recovery_script_sha256=shared.fh(Path(__file__)),stop_evidence=metadata,
                    timing="Historical wall time includes post-terminator tokens. Cannot estimate corrected generation latency.",
                    interpretation="Post-hoc extraction recovery; literal JSON compliance and recovered content quality are distinct.")
                work.execute("insert into recovery_meta values(?)",(shared.dump(info),))
                work.commit()
                shared.write(out/"RECOVERY_SUMMARY.json",info)
            # Python sqlite context managers do not close connections; force closure before rename.
            work.close()
            assert shared.fh(src/"run.sqlite")==src_sha,"Source database changed during recovery"
            if dst.exists():
                raise FileExistsError(dst)
            stage.rename(dst)
        except BaseException:
            print("[incomplete recovery preserved]",stage,flush=True)
            raise
    print("\nRECOVERY SUMMARY",flush=True)
    print(json.dumps(info,indent=2,ensure_ascii=False))
    print("[SOURCE UNCHANGED]",src,flush=True)
    print("[RECOVERED]",dst,flush=True)
    print("[NO NEW GENERATIONS / NO LLM FORWARD PASSES]",flush=True)


def recovery_info(dst):
    p=dst/"RECOVERY/RECOVERY_SUMMARY.json"
    if not p.is_file():
        raise FileNotFoundError("Run audit first: "+str(p))
    return json.loads(p.read_text())


def current_status(dst):
    info=recovery_info(dst)
    with readonly(dst/"run.sqlite") as db:
        n=db.execute("select count(*) from pred").fetchone()[0]
        ll=db.execute("select count(*) from ll").fetchone()[0]
        assert n==info["original_predictions"]
        print(f"Predictions retained: {n}/{info['original_predictions']}")
        print(f"Likelihood retained/completed: {ll}/{info['original_likelihood']}; remaining={info['original_likelihood']-ll}")
        cfg=json.loads(db.execute("select config from meta").fetchone()[0])
        for (m,) in db.execute("select distinct m from jobs order by m"):
            j=db.execute("select count(*) from ll where m=?",(m,)).fetchone()[0]
            print(f"{m:27s} LL {j}/{cfg['ll_model']}; remaining {cfg['ll_model']-j}")
    return info,ll


def score(args,src,dst,eng):
    info,ll=current_status(dst)
    if ll==info["original_likelihood"]:
        print("[nothing to rescore]")
        return
    env=dict(os.environ,RUN=str(dst),ONLY=args.only,FAST_LL="1",FAST_CHUNK="32",DEVICE_MAP=args.device_map)
    print("[rescore] exact original serial teacher forcing, only missing cells; no generate()",flush=True)
    subprocess.run([sys.executable,"-u",str(eng/"main.py"),"likelihood"],env=env,check=True)
    current_status(dst)


def report(args,src,dst,eng):
    info,ll=current_status(dst)
    if ll!=info["original_likelihood"]:
        raise ValueError("Missing corrected POSIX cells. Run rescore first; original untrimmed scores cannot be substituted.")
    env=dict(os.environ,RUN=str(dst),ONLY="all")
    env.setdefault("CPU_WORKERS","6")
    env.setdefault("FAST_EMBED_BATCH","128")
    env.setdefault("BOOT","2000")
    # Main exports the corrected parsed view and the original generation IDs up to the
    # proven turn ending. The unmodified original run and first_turn_raw remain available.
    subprocess.run([sys.executable,"-u",str(eng/"main.py"),"analyze"],env=env,check=True)
    latest=dst/"LATEST"
    p=latest/"audit.json"
    audit=json.loads(p.read_text())
    audit["recovery"]=info
    audit["recovery_raw_note"]="pred.raw is the extracted evaluation view. recovery_pred.first_turn_raw preserves actual emitted first-turn text. Original raw and tokens remain in RQ_RUN_1."
    audit["earlier_fast_sessions_note"]="Original fast_sessions/batches/items refer to all original generation work including overrun; subsequent sessions describe targeted rescoring."
    t=p.with_suffix(".tmp")
    t.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n")
    os.replace(t,p)
    shutil.copytree(dst/"RECOVERY",latest/"RECOVERY")
    # Compact archive retains diagnostic evidence without the raw examples or per-job texts.
    subprocess.run([sys.executable,"-u",str(eng/"main.py"),"summary"],env=env,check=True)
    import zipfile
    with zipfile.ZipFile(latest/"RQ_summary.zip","a",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("RECOVERY_SUMMARY.json","MAIN_QUALITY.csv","MAIN_BY_MODEL_DATASET.csv",
                     "PAIRED_SUPPORT.csv","WINDOW_SUMMARY.csv","REMAINING_FAILURES.csv","LL_REMAINING.csv"):
            z.write(latest/"RECOVERY"/name,"RECOVERY/"+name)
    print("[REPORT]",latest.resolve(),flush=True)


def probe(args,src,dst,eng):
    """Small isolated pilot with corrected EOS. Does not select/rewrite any evaluation output."""
    import torch
    import engine, shared, metrics
    from templates import tokenizer
    recovery_info(dst)
    selected=[m for m in shared.LLMS if args.only in {"all",m,shared.envs()[m].lower()}]
    if not selected:
        raise ValueError("Invalid --only")
    out=dst/"RECOVERY"/("PROBE_"+time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(exist_ok=False)
    rows=[]
    with readonly(src/"run.sqlite") as db, readonly(dst/"run.sqlite") as fixed:
        cfg=shared.verify(db,selected)
        specs=shared.read(src/"manifests/training_demos_and_schemas.json")
        # A single deterministic short calibration record per setting, same across models.
        ids=db.execute("""select r.s,j.k,max(j.ninput) peak from records r join jobs j using(k)
                        where r.split='calibration' and j.w=0 and j.c in ('P1','P6')
                        group by r.s,j.k order by r.s,peak,j.k""").fetchall()
        picks={}
        for s,k,_ in ids:
            picks.setdefault(s,k)
        print(f"[probe] {2*len(picks)*len(selected)} max generations; no writes to either database",flush=True)
        for m in selected:
            model,tok=engine.load_model(m,cfg,args.device_map)
            stop,evidence=stop_ids(tok,Path(cfg["models"][m]["path"]))
            dev=model.get_input_embeddings().weight.device
            for s,k in picks.items():
                for j in db.execute("""select j.*,r.body from jobs j join records r using(k)
                    where j.k=? and j.w=0 and j.m=? and j.c in ('P1','P6') order by j.c""",(k,m)):
                    x=shared.unpack(j["ids"])
                    assert shared.H(x)==j["tsha"]
                    x=torch.tensor([x],dtype=torch.long,device=dev)
                    with torch.inference_mode():
                        y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),
                          max_new_tokens=j["budget"],num_beams=1,num_return_sequences=1,
                          do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id,
                          eos_token_id=sorted(stop),return_dict_in_generate=False,
                          output_scores=False)[0,x.size(1):].tolist()
                    y,at,end=first_turn(y,stop)
                    raw=tok.decode(y,skip_special_tokens=True).strip()
                    record=shared.unpack(j["body"])
                    spec=specs[s]["spec"]
                    p=shared.unpack(j["prompt"])
                    payload,rule,jv,v,err=recover_payload(metrics,record,raw,p,spec)
                    obj=metrics.strict(payload) if v else None
                    old=fixed.execute("select new_valid from recovery_pred where id=?",(j["id"],)).fetchone()[0]
                    before=fixed.execute("select ids from pred where id=?",(j["id"],)).fetchone()[0]
                    row=dict(model=m,setting=s,condition=j["c"],id=j["id"],tokens=len(y),
                             stop_id=end,old_recovered_valid=old,probe_valid=v,probe_json=jv,
                             same_tokens=(y==shared.unpack(before)),quality=metrics.evaluate(record,obj)["quality"],
                             rule=rule,failure=err,raw=raw)
                    rows.append(row)
                    with (out/"probe.jsonl").open("a",encoding="utf-8") as f:
                        f.write(shared.dump(row)+"\n")
                    print("[probe]",m,s,j["c"],f"valid={v} old={old} identical={row['same_tokens']} eos={end} tokens={len(y)}",flush=True)
            del model,tok
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    shared.table(out/"PROBE_SUMMARY.csv",[{k:v for k,v in row.items() if k!="raw"} for row in rows])
    print("[COMPLETE]",out,"No evaluation generation has been changed.",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["audit","status","rescore","report","probe"])
    parser.add_argument("--root",default="/home/tahiti/PromptStressLab")
    parser.add_argument("--source")
    parser.add_argument("--dest")
    parser.add_argument("--engine")
    parser.add_argument("--only",default="all")
    parser.add_argument("--device-map",default="auto")
    args=parser.parse_args()
    args.only=args.only.lower()
    src,dst,eng=setup(args)
    if args.stage in ("audit","status"):
        os.environ["CUDA_VISIBLE_DEVICES"]=""
    if args.stage=="audit":
        audit(args,src,dst,eng)
    elif args.stage=="status":
        current_status(dst)
    elif args.stage=="rescore":
        score(args,src,dst,eng)
    elif args.stage=="report":
        report(args,src,dst,eng)
    elif args.stage=="probe":
        probe(args,src,dst,eng)


if __name__=="__main__":
    main()
