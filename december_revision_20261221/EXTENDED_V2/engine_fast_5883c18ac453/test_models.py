"""Small random local models. No downloads or use of experiment responses."""

import os
import tempfile
from pathlib import Path

from engine import generate, load_model, score_raw
from shared import DDL, ENC, LLMS, H, P, codeid, conn, dump, model_proof, pack, runtime


def interrupted_run(net, tok, model_id, d):
    """Two windows with a partial score grid. Exercise OOM retry, empty and identical answers."""
    from unittest.mock import patch

    import fast_engine as fast
    import torch
    from shared import unpack

    db = conn(Path(d) / "interruption.sqlite")
    db.executescript(DDL + fast.AUDIT_DDL)
    sid = db.execute("insert into fast_sessions(m) values(?)", (model_id,)).lastrowid
    db.execute(
        "insert into records values(?,?,?,?,?,?,?,?)",
        ("ev", "CUAD", "evaluation", "pair", "contract", 0, 2, pack({})),
    )
    for w in range(2):
        for i, c in enumerate(P):
            ids = [1] + [4 + w] * (48 + 3 * i)
            db.execute(
                "insert into jobs values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    f"{w}/{c}",
                    "ev",
                    model_id,
                    c,
                    w,
                    0,
                    10,
                    12,
                    len(ids),
                    H(c),
                    H(ids),
                    pack(c),
                    pack(ids),
                ),
            )
    db.commit()
    limits = fast.Limits(model_id, net, 2048)
    limits.cap["gen"] = 8
    limits.cap["ll"] = 8
    limits.chunk = 32
    calls = []

    def mock_gen(model, tok, xs, budget):
        calls.append(len(xs))
        if len(xs) > 4:
            raise torch.cuda.OutOfMemoryError("synthetic gen")
        if len(calls) == 3:
            raise InterruptedError("synthetic interruption")
        return [("synthetic", ([3, 5, 6] * 3 if len(x) % 2 else []), "eos") for x in xs]

    with patch.object(fast, "generate_batch", mock_gen):
        try:
            fast.process(
                db,
                model_id,
                net,
                tok,
                limits,
                sid,
                "gen",
                fast.generation_jobs(db, model_id, 2048),
                0,
                12,
            )
        except InterruptedError:
            pass
        else:
            raise AssertionError("fault not exercised")
        n = fast.counts(db, model_id)[1]
        assert n == 4 and calls == [8, 4, 4], (n, calls)
        pending = fast.generation_jobs(db, model_id, 2048)
        assert len(pending) == 8
        fast.process(db, model_id, net, tok, limits, sid, "gen", pending, n, 12)
    assert fast.counts(db, model_id) == (12, 12, 0)
    # A previous score can be reused for another identical target in this window only.
    row = db.execute(
        "select j.ids x,p.ids y from jobs j join pred p using(id) where j.id='0/P1'"
    ).fetchone()
    x, y = unpack(row["x"]), unpack(row["y"])
    assert y
    known = score_raw(net, x, y, 7)
    db.execute(
        "insert into ll values(?,?,?,?,?,?,?,?)",
        (model_id, "ev", 0, "P1", "P1", len(y), known, 10.0),
    )
    db.commit()
    jobs, copies = fast.score_jobs(db, model_id, 2048)
    assert len(copies) == 38 and len(jobs) == 11
    with db:
        db.executemany("insert into ll values(?,?,?,?,?,?,?,?)", copies)
    chunks = []
    orig = fast.lp_many

    def flaky(model, rows, chunk, pad):
        chunks.append((len(rows), chunk))
        if len(rows) > 4 or chunk > 8:
            raise torch.cuda.OutOfMemoryError("synthetic score")
        return orig(model, rows, chunk, pad)

    with patch.object(fast, "lp_many", flaky):
        fast.process(db, model_id, net, tok, limits, sid, "ll", jobs, 1 + len(copies), 72)
    assert fast.counts(db, model_id) == (12, 12, 72) and len(chunks) >= 4
    assert fast.score_jobs(db, model_id, 2048) == ([], [])
    assert db.execute("select count(*) from ll where n=0 and total is null").fetchone()[0] == 36
    for j in db.execute("""select distinct s.ids x,p.ids y,l.total from ll l join jobs s on s.c=l.src and s.w=l.w
                     join jobs t on t.c=l.tgt and t.w=l.w join pred p on p.id=t.id where l.n>0"""):
        assert abs(score_raw(net, unpack(j["x"]), unpack(j["y"]), 7) - j["total"]) < 1e-4
    assert db.execute("pragma integrity_check").fetchone()[0] == "ok"
    print(
        "[PASS] interrupted run, synthetic GPU OOM, empty outputs, aliases and windowed evaluation",
        model_id,
    )
    db.close()


def tiny():
    import tokenizers as tk
    import torch
    import transformers as hf
    from templates import chat

    torch.set_num_threads(1)
    torch.manual_seed(121)
    common = dict(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    gem = hf.Gemma3TextConfig(
        **common, sliding_window=32, layer_types=["sliding_attention", "full_attention"]
    )
    vis = hf.SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=16,
        patch_size=4,
    )
    cfg = hf.Gemma3Config(
        text_config=gem.to_dict(),
        vision_config=vis.to_dict(),
        mm_tokens_per_image=4,
        image_token_index=124,
        boi_token_index=125,
        eoi_token_index=126,
    )
    models = [
        hf.Qwen3ForCausalLM(hf.Qwen3Config(**common)),
        hf.Gemma3ForConditionalGeneration(cfg),
        hf.MistralForCausalLM(hf.MistralConfig(**common, sliding_window=32)),
    ]
    tokenizer = tk.Tokenizer(
        tk.models.WordLevel(
            {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "Hi": 4}, unk_token="[UNK]"
        )
    )
    tokenizer.pre_tokenizer = tk.pre_tokenizers.Whitespace()
    tt = hf.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    tt.chat_template = "{{ bos_token }}{{ messages[0]['content'] }} Hello"
    os.environ["TEST_CPU"] = "1"
    for m, model in zip(LLMS, models):
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            tt.save_pretrained(d)
            config = {"models": {m: {"path": d}}}
            net, tok = load_model(m, config, "cpu")
            x = chat(tok, m, "Hi " * 68)
            raw, y, stop = generate(net, tok, x, 4)
            assert len(y) <= 4
            y = [4, 5, 6, 9, 10, 9, 14, 7, 9, 18, 8] * 4
            with torch.inference_mode():
                z = net(input_ids=torch.tensor([x + y]), use_cache=False).logits[0, len(x) - 1 : -1]
                ref = -torch.nn.functional.cross_entropy(
                    z.float(), torch.tensor(y), reduction="sum"
                ).item()
            for chunk in (1, 7, 32):
                score = score_raw(net, x, y, chunk)
                print(m, chunk, "full", ref, "stream", score)
                assert abs(score - ref) < 1e-3
            assert score_raw(net, x, [], 7) is None
            from fast_engine import generate_batch, lp_many, trim

            seqs = [x, x[3:12], x[:29], x[:38]]
            assert generate_batch(net, tok, seqs, 5) == [generate(net, tok, s, 5) for s in seqs]
            assert trim(tok, [5, 2, 0, 0], 4)[1:] == ([5], "eos")
            rows = [(x, y), (x, y[:9]), (seqs[1], y[1:]), (x, y[:1]), (seqs[3], y[:15])]
            for items in (rows, rows[:2], rows[2:], [(x, y[:1]), (x, y[1:2])]):
                refs = [score_raw(net, a, b, 7) for a, b in items]
                for chunk in (3, 16, 48):
                    v = lp_many(net, items, chunk, tok.pad_token_id)
                    error = max(abs(a - b) for a, b in zip(refs, v))
                    print("[batch]", m, len(items), chunk, "max abs error", error)
                    assert error < 0.0005, (refs, v)
            from engine import work

            db = conn(Path(d) / "smoke.sqlite")
            db.executescript(DDL)
            db.execute(
                "insert into records values(?,?,?,?,?,?,?,?)",
                ("fixture", "SciERC", "calibration", "rid", "group", 0, 1, pack({})),
            )
            db.execute(
                "insert into meta values(?)",
                (
                    dump(
                        dict(
                            runtime=runtime(),
                            code=codeid(),
                            models={m: model_proof(Path(d))},
                            contexts={m: 2048},
                            ll_model=16,
                        )
                    ),
                ),
            )
            for i, c in enumerate(P):
                ids = x[: len(x) - i]
                db.execute(
                    "insert into jobs values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (c, "fixture", m, c, 0, 0, 10, 4, len(ids), H(c), H(ids), pack(c), pack(ids)),
                )
            db.commit()
            work(db, m, "pilot", 7, "cpu")
            assert db.execute("select count(*) from ll").fetchone()[0] == 4
            checkpoint = db.execute("select * from pred order by id").fetchall()
            assert len(checkpoint) == 2
            from fast_engine import work as fast_work
            from shared import unpack

            llcheck = db.execute("select * from ll order by src,tgt").fetchall()
            fast_work(db, m, "run", "cpu")
            assert db.execute("select count(*) from ll").fetchone()[0] == 16
            assert (
                db.execute("select * from pred where id in ('P5','P6') order by id").fetchall()
                == checkpoint
            )
            assert (
                db.execute(
                    "select * from ll where src in ('P5','P6') and tgt in ('P5','P6') order by src,tgt"
                ).fetchall()
                == llcheck
            )
            assert (
                db.execute("select max(batch_size) from fast_batches where phase='gen'").fetchone()[
                    0
                ]
                > 1
            )
            assert (
                db.execute("select max(batch_size) from fast_batches where phase='ll'").fetchone()[
                    0
                ]
                > 1
            )
            for j in db.execute("select j.ids x,p.ids y from jobs j join pred p using(id)"):
                assert generate(net, tok, unpack(j["x"]), 4)[1] == unpack(j["y"])
            for j in db.execute("""select s.ids x,p.ids y,l.total from ll l join jobs s on s.c=l.src
                                join jobs t on t.c=l.tgt join pred p on p.id=t.id"""):
                ref = score_raw(net, unpack(j["x"]), unpack(j["y"]), 7)
                assert (ref is None and j["total"] is None) or abs(ref - j["total"]) < 1e-4
            snapshot = db.total_changes
            fast_work(db, m, "run", "cpu")
            assert snapshot == db.total_changes
            interrupted_run(net, tok, m, d)
            print("[PASS] resume and score cells checked", m)
            db.close()
    # Exercise the concrete encoding paths including CLIP projections.
    import metrics
    import numpy as np
    from metrics import embed

    with tempfile.TemporaryDirectory() as d:
        metrics.RUN = Path(d)
        cfgtext = hf.CLIPTextConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            max_position_embeddings=77,
            projection_dim=16,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        cfgvision = hf.CLIPVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            image_size=16,
            patch_size=4,
        )
        clipconfig = hf.CLIPConfig(
            text_config=cfgtext.to_dict(), vision_config=cfgvision.to_dict(), projection_dim=16
        )
        encoders = [
            hf.MPNetModel(
                hf.MPNetConfig(
                    hidden_size=32,
                    num_attention_heads=4,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    vocab_size=128,
                    max_position_embeddings=514,
                )
            ),
            hf.BertModel(
                hf.BertConfig(
                    hidden_size=32,
                    num_attention_heads=4,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    vocab_size=128,
                )
            ),
            hf.CLIPModel(clipconfig),
        ]
        for m, net in zip(ENC, encoders):
            path = Path(d) / m
            net.save_pretrained(path)
            tt.save_pretrained(path)
            v, info = embed(m, path, ["Hi", "Hi Hi", "Hi " * 580], model_proof(path), "cpu", 2)
            assert v.shape == (3, 16 if m == "clip" else 32) and np.allclose(
                np.linalg.norm(v, axis=1), 1
            )
            assert info["truncated"] == 1
    print("PASS three embedding paths")
    print("PASS three causal architectures, greedy generation and cached teacher forcing")


if __name__ == "__main__":
    tiny()
