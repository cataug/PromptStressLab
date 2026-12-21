"""Only input features, schema from train and three train demos are visible to renderers."""

import os
import re

from shared import LIMIT, LLMS, OLD, P, check, dump, read


def task_input(r, text):
    s = r["setting"]
    if s == "CUAD":
        return "Question: " + r["question"] + "\nContract passage:\n" + text
    if s == "DocRED":
        cl = {
            c["id"]: list(dict.fromkeys((m["sentence_index"], m["text"]) for m in c["mentions"]))
            for c in r["clusters"]
        }
        return (
            "Sentences:\n"
            + "\n".join(f"{i}: {t}" for i, t in enumerate(text.split("\n")))
            + "\nClusters (sentence, mention):\n"
            + dump(cl)
        )
    if s in OLD:
        return text
    return " ".join(f"{i}:{t}" for i, t in enumerate(r["tokens"]))


def demo(d, i):
    s = d["setting"]
    t = d["input_text"]
    if s == "CUAD":
        # A compact excerpt only for the teaching example. Evaluation never reads offsets.
        ans = d["gold"]["answers"]
        a = ans[0]["start_char"] if ans else 0
        b = ans[0]["end_char"] if ans else 0
        lo = max(0, a - 260)
        hi = min(len(t), max(lo + 900, b + 100))
        t = t[lo:hi]
        out = {
            "answers": list(
                dict.fromkeys(
                    x["text"] for x in ans if lo <= x["start_char"] and x["end_char"] <= hi
                )
            )
        }
    elif s == "DocRED":
        out = {"relations": d["gold"]["relations"]}
    else:
        out = {
            "entities": [{k: e[k] for k in ("start", "end", "type")} for e in d["gold"]["entities"]]
        }
    return f"Demonstration {i}\nINPUT:\n{task_input(d, t)}\nOUTPUT:\n{dump(out)}"


GLOSS = {
    "misc": "other named entity",
    "organisation": "named organization",
    "field": "research area",
    "metrics": "evaluation measure",
    "programlang": "programming language",
    "algorithm": "named computational procedure",
    "literarygenre": "genre of written work",
    "musicalartist": "individual performer or composer",
    "musicalinstrument": "kind of instrument played",
    "musicgenre": "style of music",
    "politicalparty": "political party or coalition",
    "chemicalcompound": "substance with multiple elements",
    "chemicalelement": "element of the periodic table",
    "astronomicalobject": "celestial body or system",
    "academicjournal": "scholarly journal",
    "task": "research objective",
    "organisationname": "organization name",
    "researcher": "individual conducting research",
    "university": "higher education institution",
    "conference": "organized academic meeting",
    "country": "sovereign state",
    "location": "named place",
    "person": "named individual",
    "product": "named product or system",
    "award": "prize or distinction",
    "poem": "title of a poem",
    "writer": "author of literary work",
    "event": "named occurrence",
    "book": "book title",
    "magazine": "periodical title",
    "song": "song title",
    "album": "music album",
    "band": "musical group",
    "politician": "political office holder or candidate",
    "election": "vote for public office",
    "scientist": "individual studying a scientific discipline",
    "discipline": "branch of science",
    "enzyme": "named biochemical catalyst",
    "protein": "protein name",
    "theory": "scientific theory or law",
}


def expand(x):
    return GLOSS.get(x, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", x).replace("_", " ").lower())


def blocks(s, spec):
    if s == "DocRED":
        task = (
            "Extract directed relations supported by the document between the supplied entity clusters. Use the given cluster IDs and these relation codes: "
            + ", ".join(spec["relation_types"])
            + "."
        )
        schema = '{"relations":[{"head":"cluster ID","type":"relation code","tail":"cluster ID"}]}'
        ground = "Preserve direction. Both endpoints must be supplied cluster IDs. Read across sentences. Do not infer a fact from co-occurrence."
        defs = "Relation code glossary:\n" + "\n".join(
            f"{k} = {v}" for k, v in sorted(spec["rel_info"].items())
        )
        neg = "Do not reverse a relation just because both entities occur together. Check the evidence, code and ordered IDs."
    elif s == "CUAD":
        task = "Extract all distinct, exact spans answering the question from this contract passage. Return an empty answers array if none apply."
        schema = '{"answers":["verbatim span"]}'
        ground = "Copy contiguous passages verbatim. Exclude unsupported answers. Do not merge disconnected passages."
        defs = "An answer is text that explicitly addresses the requested provision. Multiple passages can independently answer one question. The empty array denotes absence of evidence in this passage."
        neg = "A mention of a party alone does not answer a question about contract duration. Check each answer against the exact question, its wording and its boundaries."
    else:
        types = spec["entity_types"]
        task = (
            "Extract all XBRL financial spans" if s == "FiNER-139" else "Extract named entities"
        ) + (
            " from numbered tokens. Return zero-based start (inclusive) and end (exclusive) token indices as integers. Allowed types: "
            + ", ".join(types)
            + "."
        )
        schema = '{"entities":[{"start":0,"end":1,"type":"allowed type"}]}'
        ground = "Use actual token positions. Extract only explicit contiguous mentions. Include repeated mentions at their own positions."
        defs = (
            "Financial tags are XBRL concepts. Match each number to the financial measure described in its context. The following strings expand the tag names.\n"
            if s == "FiNER-139"
            else "Type glossary:\n"
        )
        defs += "\n".join(f"{x} = {expand(x)}" for x in types)
        neg = "A mention consisting only of token 3 starts at 3 and ends at 4. Do not include an unrelated neighbouring token. Verify label and both indices."
    fmt = "Return exactly one valid JSON object with the specified keys and arrays. No markdown, prose, comments or extra keys."
    grd = ground + " When no item is supported, return an empty array."
    chk = (
        "Negative example and final checks:\n"
        + neg
        + " Recheck the JSON syntax and omit duplicates."
    )
    remind = "Follow every rule. Recheck all values and labels. Do not include an explanation before or after the JSON."
    return task, schema, fmt, grd, defs, chk, remind


def renderer(r, specs, t):
    s = r["setting"]
    spec = specs[s]["spec"]
    demos = specs[s]["demos"]
    if s in OLD:
        import psl_common

        return {
            c: psl_common.build_prompt(
                dataset=s,
                record={"input_text": t},
                condition=c,
                demos=demos,
                relation_types=spec["relation_types"],
            )
            for c in P
        }
    task, schema, fmt, grd, defs, chk, remind = blocks(s, spec)
    ex = [demo(d, i + 1) for i, d in enumerate(demos)]
    three = "\n\n".join(ex)
    base = [task, fmt, grd]
    parts = {
        "P1": [task, "Return JSON matching this schema."],
        "P2": [task, fmt],
        "P3": base,
        "P4": base + [ex[0]],
        "P5": base + [defs, three],
        "P6": base + [defs, chk, remind, three],
        "A2": base + [three],
        "A3": base + [defs],
        "A4": base + [chk],
        "A6": [
            task,
            "JSON only. Use supported values and allowed labels. Empty arrays for absence.",
            defs,
            chk,
            three,
        ],
    }
    tail = "\nSchema:\n" + schema + "\nINPUT:\n" + task_input(r, t)
    result = {k: "\n".join(v) + tail for k, v in parts.items() if k in P or r["ablation"]}
    if r["ablation"]:
        result["A5"] = (result["P3"][: -len(tail)], tail)
    return result


def tokenizer(path):
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    except (ValueError, TypeError):
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False)
    if not tok.chat_template:
        if (path / "chat_template.json").is_file():
            tok.chat_template = read(path / "chat_template.json")["chat_template"]
        elif (path / "chat_template.jinja").is_file():
            tok.chat_template = (path / "chat_template.jinja").read_text()
    check(
        tok.chat_template and tok.eos_token_id is not None,
        f"Missing local chat template/EOS: {path}",
    )
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def chat(tok, m, prompt):
    opts = {"enable_thinking": False} if m == LLMS[0] else {}
    rendered = tok.apply_chat_template(
        [dict(role="user", content=prompt)], tokenize=False, add_generation_prompt=True, **opts
    )
    ids = tok.encode(rendered, add_special_tokens=False, verbose=False)
    check(
        ids and not (len(ids) > 1 and ids[0] == ids[1] == tok.bos_token_id),
        "Empty prefix or duplicate BOS",
    )
    return ids


def encode(ts, m, tok):
    out = {}
    for c, p in ts.items():
        if c == "A5":
            a, z = p
            goal = len(out["P6"][1])
            unit = "\nUse only permitted values. Verify the input and return valid JSON."

            def choice(n):
                b = a + unit * n + z
                return b, chat(tok, m, b)

            lo, hi = 0, max(1, goal // max(1, len(tok.encode(unit, add_special_tokens=False))) + 4)
            while len(choice(hi)[1]) < goal:
                hi *= 2
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if len(choice(mid)[1]) < goal:
                    lo = mid
                else:
                    hi = mid
            out[c] = min((choice(lo), choice(hi)), key=lambda x: abs(len(x[1]) - goal))
        else:
            out[c] = (p, chat(tok, m, p))
    return out


def context(tok, path, maxctx):
    cfg = read(path / "config.json")
    limits = [
        int(v)
        for v in (
            getattr(tok, "model_max_length", None),
            cfg.get("text_config", {}).get("max_position_embeddings"),
            cfg.get("max_position_embeddings"),
            maxctx,
        )
        if v and 0 < int(v) < 10**8
    ]
    check(limits, "No finite context limit")
    return min(limits)


def windows(r, specs, toks, contexts):
    """Same text windows across models and conditions. Check even the longest ablation."""
    t = r["input_text"]
    if r["setting"] == "CUAD":
        cap = int(os.environ.get("CUAD_CTX", "16384"))
        contexts = {m: min(limit, cap) for m, limit in contexts.items()}
    budget = LIMIT.get(r["setting"], 768)
    start = 0
    while start < len(t):
        # Bound initial CUAD tokenization work even for multi-megabyte contracts.
        end = min(start + min(contexts.values()) * 5, len(t)) if r["setting"] == "CUAD" else len(t)
        while True:
            if end < len(t):
                p = t.rfind(" ", max(start + 1, end - 256), end)
                if p > start:
                    end = p + 1
            ts = renderer(r, specs, t[start:end])
            results = {}
            for m, tok in toks.items():
                results[m] = encode(ts, m, tok)
                peak = max(len(ids) for _, ids in results[m].values())
                if peak + budget > contexts[m]:
                    break
            else:
                break
            check(
                r["setting"] == "CUAD",
                f"{r['record_id']}/{m} exceeds context: {peak}+{budget}>{contexts[m]}. No silent truncation. Raise CTX if supported.",
            )
            check(
                end - start > 512,
                f"CUAD overhead exceeds context, check CTX and demonstration lengths ({m})",
            )
            end = start + int(
                (end - start) * max(0.30, min(0.86, 0.95 * (contexts[m] - budget) / peak))
            )
        yield start, end, results
        if end == len(t):
            break
        start = max(start + (end - start) // 2, end - 1400)
        aligned = t.find(" ", start, min(end, start + 200))
        if aligned != -1 and aligned + 1 < end:
            start = aligned + 1
