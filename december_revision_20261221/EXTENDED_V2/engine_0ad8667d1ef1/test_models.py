"""Small random local models. No downloads or use of experiment responses."""

import os
import tempfile
from pathlib import Path

from engine import generate, load_model, score_raw
from shared import DDL, ENC, LLMS, H, P, codeid, conn, dump, model_proof, pack, runtime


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
            work(db, m, "run", 7, "cpu")
            assert db.execute("select count(*) from ll").fetchone()[0] == 16
            assert (
                db.execute("select * from pred where id in ('P5','P6') order by id").fetchall()
                == checkpoint
            )
            work(db, m, "run", 7, "cpu")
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
