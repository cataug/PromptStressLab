"""Analysis with group-resampled uncertainty, ties, matched supports and held-out families."""

import itertools
import os
import warnings

import numpy as np
import pandas as pd
from metrics import SCORES
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from shared import CROSS, ENC, GENERIC, check, family, jsonl, seed, unpack

B = int(os.environ.get("BOOT", "2000"))
DIST = list(SCORES) + ["posix"]
BUDGETS = GENERIC["budgets"]


def ratio(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(
            x, y, out=np.full(np.broadcast(x, y).shape, np.nan), where=np.asarray(y) > 0
        )


def interval(vals, point, name, p=False):
    a = np.asarray(vals)
    a = a[np.isfinite(a)]
    ok = np.isfinite(point) and len(a) >= max(5, int(B * 0.8))
    lo, hi = np.quantile(a, [0.025, 0.975]) if ok else (np.nan, np.nan)
    z = {name: point, name + "_lo": lo, name + "_hi": hi, name + "_usable_boot": len(a)}
    if p:
        z[name + "_p"] = (
            (1 + np.sum(abs(a - point) >= abs(point) - 1e-12)) / (len(a) + 1)
            if ok and np.ptp(a) > 1e-12
            else np.nan
        )
    return z


def holm(rows, key):
    p = key + "_p"
    ordered = sorted((r for r in rows if np.isfinite(r.get(p, np.nan))), key=lambda r: r[p])
    mx = 0.0
    for i, r in enumerate(ordered):
        mx = max(mx, min(1.0, (len(ordered) - i) * r[p]))
        r[p + "_holm"] = mx
        r[p + "_family_n"] = len(ordered)


def groups(g):
    return np.unique(g["group"].to_numpy(), return_inverse=True)


def weights(g, label):
    idx, iv = groups(g)
    n = len(idx)
    if n < 2 or B <= 0:
        return
    rng = np.random.default_rng(seed("cluster", label))
    for start in range(0, B, 128):
        b = min(128, B - start)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=b)
        yield counts[:, iv].astype(np.float64)


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or len(set(x[ok])) < 2 or len(set(y[ok])) < 2:
        return np.nan
    a, b = rankdata(x[ok]), rankdata(y[ok])
    return float(np.corrcoef(a, b)[0, 1])


def tied_ranks(x, w):
    # Weighted mid-ranks are recomputed after each cluster resample, including ties.
    ix = np.argsort(x, kind="stable")
    start = np.r_[0, np.flatnonzero(np.diff(x[ix]) != 0) + 1]
    cnt = np.add.reduceat(w[:, ix], start, axis=1)
    mid = cnt.cumsum(1) - 0.5 * cnt
    rev = np.empty_like(ix)
    rev[ix] = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(ix)]))
    return mid[:, rev]


def wcorr(x, y, w):
    n = w.sum(1, keepdims=True)
    a = tied_ranks(x, w) - n / 2
    b = tied_ranks(y, w) - n / 2
    return ratio((w * a * b).sum(1), np.sqrt((w * a * a).sum(1) * (w * b * b).sum(1)))


def roc_ap(y, x, w):
    # Tie groups are admitted together for both ROC and non-interpolated AP.
    i = np.argsort(-x, kind="stable")
    y = y[i]
    start = np.r_[0, np.flatnonzero(np.diff(x[i]) != 0) + 1]
    wp = w[:, i] * y
    wn = w[:, i] * (1.0 - y)
    tp = np.add.reduceat(wp, start, axis=1)
    fp = np.add.reduceat(wn, start, axis=1)
    pt = tp.cumsum(1)
    nt = fp.cumsum(1)
    pos, neg = pt[:, -1], nt[:, -1]
    roc = ratio((fp * (pt - 0.5 * tp)).sum(1), pos * neg)
    ap = ratio((tp * np.nan_to_num(ratio(pt, pt + nt))).sum(1), pos)
    ap[neg == 0] = np.nan
    return roc, ap


def risk(y, mask):
    tp = int((y * mask).sum())
    n = int(mask.sum())
    pos = int(y.sum())
    return dict(
        n=len(y),
        positive=pos,
        reviewed=n,
        review_rate=n / len(y),
        caught=tp,
        missed=pos - tp,
        unnecessary=n - tp,
        recall=tp / pos if pos else np.nan,
        precision=tp / n if n else np.nan,
        fpr=(n - tp) / (len(y) - pos) if pos < len(y) else np.nan,
    )


def operating(y, mask, g, boots):
    info = risk(y, mask)
    hit = (
        np.concatenate([ratio((w * (y * mask)).sum(1), (w * y).sum(1)) for w in boots])
        if boots
        else np.array([])
    )
    return {**info, **interval(hit, info["recall"], "recall")}, hit


def mean_ci(g, x, label, p=True):
    vals = g[x].to_numpy(dtype=float)
    a = (
        np.concatenate([ratio((w * vals).sum(1), w.sum(1)) for w in weights(g, label)])
        if g["group"].nunique() >= 2 and B
        else []
    )
    return interval(a, vals.mean(), "mean", p)


def summarize(g, by, cols):
    gg = g.groupby(by, sort=True, dropna=False)
    return gg.agg(
        n=("k", "size"), n_groups=("group", "nunique"), **{c: (c, "mean") for c in cols if c in g}
    ).reset_index()


def identity(s, m, g):
    return dict(setting=s, family=family(s), model=m, n=len(g), n_groups=g["group"].nunique())


def records_required(df, cols):
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df


def save(p, df):
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        df.to_csv(p, index=False, float_format="%.10g")


def score_changes(df, path, ablation):
    rows = []
    for (s, m, t), g in df.groupby(["setting", "model", "transition"]):
        raw = identity(s, m, g)
        out = dict(
            **raw,
            transition=t,
            quality_from=g.from_quality.mean(),
            quality_to=g.to_quality.mean(),
            delta_invalid=(g.invalid_to - g.invalid_from).mean(),
            mean_token_delta=g.delta_input.mean(),
            abs_change=g.magnitude.mean(),
            drop_rate=g["drop"].mean(),
            valid_pairs=int(g.both_valid.sum()),
            **{name: g[name].mean() for name in SCORES},
            **mean_ci(g, "delta", s + m + t),
        )
        if ablation:
            a, b = t.split("->")
            aliases = {"P3": "A0", "P4": "A1"}
            out["contrast"] = aliases.get(a, a) + "->" + aliases.get(b, b)
        rows.append(out)
    for contrast in sorted(set(r["transition"] for r in rows)):
        holm([r for r in rows if r["transition"] == contrast], "mean")
    save(path, rows)


def process_groups(func, tasks):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    ncpu = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    workers = min(len(tasks), ncpu, int(os.environ.get("CPU_WORKERS", "6")))
    check(workers > 0, "CPU_WORKERS must be positive")
    print("[bootstrap]", func.__name__, len(tasks), "groups", workers, "workers", flush=True)
    if workers == 1:
        yield from map(func, tasks)
    else:
        # Keep SQLite and CUDA in the parent. Draws depend on the group seed, never worker order.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            yield from pool.map(func, tasks)


def _rq2_group(args):
    s, m, g, d, field_data, spec = args
    summary, ag, dr, fields = [], [], [], []
    valid = g[g.both_valid == 1]
    for metric in DIST + ["mpnet_active"]:
        v = valid[np.isfinite(valid[metric])]
        for target in ("magnitude", "delta", "delta_partial", "delta_relation"):
            f = v[v[target].notna()]
            x = f[metric].to_numpy(float)
            y = f[target].to_numpy(float)
            if target.startswith("delta_"):
                y = np.abs(y)
            r = corr(x, y)
            b = []
            if target in ("magnitude", "delta") and np.isfinite(r) and f["group"].nunique() > 1:
                b = np.concatenate([wcorr(x, y, w) for w in weights(f, s + m + target)])
            label = "abs_" + target if target.startswith("delta_") else target
            summary.append(
                dict(
                    **identity(s, m, f),
                    target=label,
                    metric=metric,
                    **interval(b, r, "rho", True),
                    n_available=len(g),
                )
            )
    for a, b in itertools.combinations(ENC, 2):
        for unit, u in (("transition", valid), ("document", d)):
            ag.append(
                dict(
                    **identity(s, m, u.dropna(subset=[a, b])),
                    unit=unit,
                    a=a,
                    b=b,
                    rho=corr(u[a].to_numpy(), u[b].to_numpy()),
                )
            )
    for metric in DIST:
        for ref in ("prosa_style_pss", "posix"):
            if ref == metric:
                continue
            q = d.dropna(subset=[metric, ref])
            dr.append(
                dict(
                    **identity(s, m, q),
                    metric=metric,
                    reference=ref,
                    rho=corr(q[metric].to_numpy(), q[ref].to_numpy()),
                )
            )
    if len(valid):
        from metrics import field_names

        names = field_names(s, spec)
        rank = []
        for name in names:
            v = field_data[field_data.field == name]
            values = {e: float(v[e].sum() / len(valid)) for e in SCORES}
            fields.append(
                dict(
                    **identity(s, m, valid),
                    field=name,
                    n_active=len(v),
                    n_empty_switches=int(v.empty_switch.sum()),
                    **values,
                    **{e + "_active_mean": v[e].mean() for e in SCORES},
                )
            )
            if len(v):
                rank.append(values)
        for a, b in itertools.combinations(ENC, 2):
            ag.append(
                dict(
                    setting=s,
                    family=family(s),
                    model=m,
                    n=len(rank),
                    n_groups=valid["group"].nunique(),
                    unit="field_rank_ever_active",
                    a=a,
                    b=b,
                    rho=corr(np.array([v[a] for v in rank]), np.array([v[b] for v in rank])),
                )
            )
    return summary, ag, dr, fields


def rq2(ev, docs, byfield, schemas, out):
    summary, ag, dr, fields = [], [], [], []
    tasks = []
    for (s, m), g in ev.groupby(["setting", "model"]):
        d = docs[(docs.setting == s) & (docs.model == m)]
        f = byfield[(byfield.setting == s) & (byfield.model == m)]
        tasks.append((s, m, g, d, f, schemas[s]["spec"]))
    for parts in process_groups(_rq2_group, tasks):
        for target, values in zip((summary, ag, dr, fields), parts):
            target.extend(values)
    for target in ("magnitude", "delta"):
        for metric in DIST + ["mpnet_active"]:
            holm([z for z in summary if z["target"] == target and z["metric"] == metric], "rho")
    save(out / "RQ2_correlations.csv", summary)
    save(out / "RQ2_document_comparisons.csv", dr)
    save(out / "RQ2_encoder_agreement.csv", ag)
    save(out / "RQ2_field_volatility.csv", fields)


def calibrators(v):
    # Each source family gets equal weight. Within a family, average over settings.
    n = v.groupby("setting")["k"].transform("size").to_numpy()
    d = v.groupby("family")["setting"].transform("nunique").to_numpy()
    w = 1 / (n * d)
    return w / w.sum()


def transfer_features(cal, ev):
    names = ["token_jaccard", "mpnet"]
    fit = cal[cal.both_valid == 1].dropna(subset=names)
    if len(fit) == 0 or fit["drop"].nunique() < 2:
        for g in (cal, ev):
            g["fusion"] = np.nan
        return dict(fitted=0, n_fit=len(fit))
    X = fit[names].to_numpy(float)
    y = fit["drop"].to_numpy(float)
    w = calibrators(fit)
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    sd = np.maximum(sd, 1e-6)
    Z = np.column_stack([np.ones(len(y)), (X - mu) / sd])

    def obj(b):
        h = Z @ b
        return (
            np.sum(w * (np.logaddexp(0, h) - y * h)) + 0.005 * np.sum(b[1:] ** 2),
            Z.T @ (w * (expit(h) - y)) + 0.01 * np.r_[0, b[1:]],
        )

    z = minimize(obj, np.zeros(3), method="L-BFGS-B", jac=True)
    check(z.success, "Calibration fit failed " + str(z.message))
    for g in (cal, ev):
        g["fusion"] = expit(z.x[0] + ((g[names].to_numpy() - mu) / sd) @ z.x[1:])
    return dict(
        fitted=1,
        n_fit=len(fit),
        intercept=z.x[0],
        token_coef=z.x[1],
        psi_coef=z.x[2],
        token_center=mu[0],
        token_scale=sd[0],
        psi_center=mu[1],
        psi_scale=sd[1],
    )


def rq3(g, s, m, rows, extra):
    metrics = DIST + ["mpnet_active"]
    if g["fusion"].notna().any():
        metrics += ["fusion"]
    # All detectors evaluated on a paired intersection. PSS is label dependent, never a predictor.
    valid = g[g.both_valid == 1].dropna(subset=metrics)
    for event in ("drop", "change"):
        ref = identity(s, m, valid)
        y = valid[event].to_numpy(float)
        x = valid.token_jaccard.to_numpy(float)
        eligible = len(y) > 1 and 0 < y.sum() < len(y)
        draws = list(weights(valid, s + m + event)) if eligible else []
        if eligible:
            b1, b2 = roc_ap(y, x, np.ones((1, len(y))))
            bas = [roc_ap(y, x, w) for w in draws]
        for name in metrics:
            z = valid[name].to_numpy(float)
            row = dict(
                **ref,
                metric=name,
                event=event,
                n_total=len(g),
                positive=int(y.sum()),
                prevalence=y.mean() if len(y) else np.nan,
            )
            if eligible:
                u, v = roc_ap(y, z, np.ones((1, len(y))))
                stats = [roc_ap(y, z, w) for w in draws]
                for i, (label, pt, base) in enumerate(
                    (("auroc", u[0], b1[0]), ("ap", v[0], b2[0]))
                ):
                    vals = np.concatenate([a[i] for a in stats]) if stats else np.array([])
                    delta = (
                        np.concatenate([a[i] - b[i] for a, b in zip(stats, bas)])
                        if stats
                        else np.array([])
                    )
                    row.update(interval(vals, pt, label))
                    row.update(interval(delta, pt - base, label + "_vs_token", True))
            rows.append(row)
    for support, df in (
        ("valid", valid),
        ("nonempty_predictions", valid[valid.both_pred_nonempty == 1]),
        ("nonempty_gold", valid[valid.gold_nonempty == 1]),
    ):
        for tau in (0.05, 0.10, 0.20):
            y = (df.delta <= -tau + 1e-12).to_numpy(float)
            for name in metrics:
                au = ap = np.nan
                if len(y) and 0 < y.sum() < len(y):
                    t = roc_ap(y, df[name].to_numpy(float), np.ones((1, len(y))))
                    au, ap = t[0][0], t[1][0]
                extra.append(
                    dict(
                        **identity(s, m, df),
                        support=support,
                        cutoff=tau,
                        positive=int(y.sum()),
                        metric=name,
                        auroc=au,
                        ap=ap,
                    )
                )


def order_score(g, name):
    # Target schema failure precedes all finite scores. Structurally incomparable pairs
    # ending in a valid output have no semantic signal and receive last priority.
    x = g[name].to_numpy(float)
    return np.where(
        g.invalid_to.to_numpy() == 1, 1e12, np.where((g.both_valid == 1) & np.isfinite(x), x, -1.0)
    )


def tie(g):
    return np.array([seed(k, t) / float(16**12) for k, t in zip(g.k, g.transition)])


def threshold(g, x, budget, transfer):
    if not len(g):
        return np.nan, np.nan
    w = calibrators(g) if transfer else np.full(len(g), 1 / len(g))
    rank = np.argsort(-x, kind="stable")
    idx = min(len(g) - 1, int(np.searchsorted(np.cumsum(w[rank]), budget)))
    v = x[rank[idx]]
    frac = np.clip((budget - w[x > v].sum()) / w[x == v].sum(), 0, 1)
    return v, frac


def _transfer_group(args):
    s, m, g0, adj = args
    rq3rows, extra, policies, fits, curves, gate, scored = [], [], [], [], [], [], []
    g = g0.copy()
    local = adj[(adj.split == "calibration") & (adj.setting == s) & (adj.model == m)].copy()
    cal = adj[(adj.split == "calibration") & (adj.family != family(s)) & (adj.model == m)].copy()
    cal = cal[~cal.text_hash.isin(set(g.text_hash))].copy()
    check(len(cal) > 0 and family(s) not in set(cal.family), "Calibration overlap")
    check(
        not (set(local.group) & set(g.group)) and not (set(local.text_hash) & set(g.text_hash)),
        "Calibration leakage",
    )
    cross = adj[
        (adj.split == "calibration")
        & (adj.family == "CrossNER")
        & (adj.setting != s)
        & (adj.model == m)
    ].copy()
    cross = cross[~cross.text_hash.isin(set(g.text_hash))]
    fit = transfer_features(cal, g)
    fits.append(
        dict(
            target=s,
            model=m,
            source_families="|".join(sorted(set(cal.family))),
            n_cal=len(cal),
            **fit,
        )
    )
    rq3(g, s, m, rq3rows, extra)
    scored.append(g[["k", "model", "transition", "fusion"]])
    y = g["drop"].to_numpy(int)
    # Cluster draws are identical across detectors. Intervals condition on learned thresholds.
    boot = list(weights(g, s + m + "deploy"))
    token_stats = {}
    names = ["token_jaccard", "set_jaccard", *ENC, "posix", "mpnet_active"]
    if fit["fitted"]:
        names.append("fusion")
    bits = tie(g)
    gate_mask = g.invalid_to.to_numpy() == 1
    gate.append(
        dict(
            setting=s,
            model=m,
            **risk(y, gate_mask),
            new_schema_failures=int(g.schema_break.sum()),
        )
    )
    for name in names:
        score = order_score(g, name)
        for budget in BUDGETS:
            rank = np.lexsort((bits, -score))
            count = max(1, int(round(len(g) * budget)))
            top = np.zeros(len(g), bool)
            top[rank[:count]] = True
            options = [("rank_budget", top, np.nan, np.nan, 0)]
            sources = [("heldout_family", cal), ("local_cal", local)]
            if s in CROSS:
                sources.append(("crossner_domain", cross))
            for mode, src in sources:
                if name == "fusion" and mode != "heldout_family":
                    continue
                v, frac = threshold(src, order_score(src, name), budget, mode != "local_cal")
                flags = (score > v) | ((score == v) & (bits < frac))
                options.append((mode, flags, v, frac, len(src)))
            for mode, mask, v, frac, ncal in options:
                info, rep = operating(y, mask, g, boot)
                rec = info["recall"]
                k = (budget, mode)
                if name == "token_jaccard":
                    token_stats[k] = (rec, rep)
                ref, b = token_stats[k]
                vs = interval(rep - b, rec - ref, "recall_vs_token", True)
                policies.append(
                    dict(
                        setting=s,
                        family=family(s),
                        model=m,
                        n_groups=g["group"].nunique(),
                        metric=name,
                        policy=mode,
                        budget=budget,
                        cut=v,
                        tie_fraction=frac,
                        n_cal=ncal,
                        schema_alerts=int(gate_mask.sum()),
                        schema_reviewed=int((mask & gate_mask).sum()),
                        missing_signal=int(((g.both_valid == 1) & g[name].isna()).sum()),
                        **info,
                        **vs,
                    )
                )
        # An additional curve with unconditional schema alerts and semantic thresholds on valid pairs.
        vg = cal[(cal.both_valid == 1) & cal[name].notna()]
        if len(vg):
            for budget in BUDGETS:
                v, frac = threshold(vg, vg[name].to_numpy(), budget, True)
                flags = gate_mask | (
                    (g.both_valid.to_numpy() == 1) & ((score > v) | ((score == v) & (bits < frac)))
                )
                curves.append(
                    dict(
                        setting=s,
                        model=m,
                        metric=name,
                        valid_budget=budget,
                        cut=v,
                        tie_fraction=frac,
                        **risk(y, flags),
                    )
                )
    print(
        "[analysis]",
        s,
        m,
        "test transitions",
        len(g),
        "cal transfer",
        len(cal),
        "drops",
        int(y.sum()),
    )
    return rq3rows, extra, policies, fits, curves, gate, scored


def analysis_transfer(adj, out):
    rq3rows, extra, policies, fits, curves, gate, scored = [], [], [], [], [], [], []
    tasks = []
    cal = {m: g for m, g in adj[adj.split == "calibration"].groupby("model")}
    for (s, m), g in adj[adj.split == "evaluation"].groupby(["setting", "model"]):
        tasks.append((s, m, g, cal[m]))
    for parts in process_groups(_transfer_group, tasks):
        for target, values in zip((rq3rows, extra, policies, fits, curves, gate, scored), parts):
            target.extend(values)
    for event in ("drop", "change"):
        for metric in ("auroc", "ap"):
            for detector in DIST + ["fusion", "mpnet_active"]:
                if detector != "token_jaccard":
                    holm(
                        [r for r in rq3rows if r["event"] == event and r["metric"] == detector],
                        metric + "_vs_token",
                    )
    for mode in ("heldout_family", "local_cal", "rank_budget", "crossner_domain"):
        for detector in DIST + ["fusion", "mpnet_active"]:
            if detector == "token_jaccard":
                continue
            for budget in BUDGETS:
                holm(
                    [
                        r
                        for r in policies
                        if r["policy"] == mode and r["metric"] == detector and r["budget"] == budget
                    ],
                    "recall_vs_token",
                )
    save(out / "RQ3_detectors.csv", rq3rows)
    save(out / "RQ3_support_sensitivity.csv", extra)
    save(out / "RQ3_fusion_models.csv", fits)
    save(out / "RQ3_fusion_predictions.csv", pd.concat(scored, ignore_index=True))
    save(out / "RQ4_policies.csv", policies)
    save(out / "RQ4_schema_gate.csv", gate)
    save(out / "RQ4_mandatory_schema_review.csv", curves)
    f = pd.DataFrame(policies)
    cols = ["recall", "precision", "review_rate", "fpr"]
    by = ["model", "metric", "policy", "budget"]
    u = f.groupby(by + ["family"])[cols].mean().reset_index()
    v = u.groupby(by)[cols].mean().reset_index()
    v["families_with_recall"] = u.groupby(by)["recall"].count().values
    save(out / "RQ4_macro_family.csv", v)


def examples_file(db, examples, path):
    chosen = {}
    for e in examples:
        typ = (
            "loss"
            if e["delta"] <= -0.1 + 1e-12
            else "gain"
            if e["delta"] >= 0.1 - 1e-12
            else "unchanged"
            if abs(e["delta"]) < 1e-12
            else None
        )
        if typ is None:
            continue
        key = (e["setting"], typ)
        if key not in chosen or e["mpnet"] > chosen[key]["mpnet"]:
            chosen[key] = e
    rows = []
    for (s, typ), e in sorted(chosen.items()):
        r = unpack(db.execute("select body from records where k=?", (e["k"],)).fetchone()[0])
        rows.append(
            dict(
                **e,
                category=typ,
                question=r.get("question"),
                gold=r["gold"],
                source_file=r.get("source_file"),
                selection="largest MPNet drift in class, descriptive example",
            )
        )
    jsonl(path, rows)


def analyze(db, out, metrics, pairs, docs, fields, ab, examples, schemas):
    allm = pd.DataFrame(metrics)
    trans = pd.DataFrame(pairs)
    document = pd.DataFrame(docs)
    field = records_required(
        pd.DataFrame(fields), ["setting", "model", "field", "split", "empty_switch", *SCORES]
    )
    abdf = pd.DataFrame(ab)
    ev = allm[(allm.split == "evaluation") & (allm.block == "main")]
    adj = trans[trans.adjacent == 1]
    t = adj[adj.split == "evaluation"]
    d = document[document.split == "evaluation"]
    check(len(t) == 16605 and len(adj) == 21255, "Missing paired transitions")
    save(out / "quality.csv", allm)
    save(out / "all_pairs.csv", trans)
    save(out / "adjacent.csv", adj)
    save(out / "document.csv", document)
    save(out / "active_fields.csv", field)
    save(out / "ablation_pairs.csv", abdf)
    cols = [
        "quality",
        "literal_first_turn_valid",
        "recovered_valid",
        "recovered_quality",
        "normalized_valid",
        "content_quality",
        "content_entities_f1",
        "content_relations_f1",
        "content_answers_soft_f1",
        "exact",
        "partial",
        "relation_f1",
        "answerability",
        "soft_f1",
        "valid",
        "json_valid",
        "unsupported",
        "truncated",
        "input_tokens",
        "output_tokens",
        "latency",
        "amortized_seconds",
        "batch_windows",
        "pred_n",
        "gold_n",
    ]
    grouped = summarize(ev, ["setting", "model", "condition"], cols)
    micro = []
    for (s, m, c), g in ev.groupby(["setting", "model", "condition"]):

        def mf(suffix):
            den = (
                g["pred_" + ("n" if not suffix else "rel")].sum()
                + g["gold_" + ("n" if not suffix else "rel")].sum()
            )
            return 2 * g["tp" + suffix].sum() / den if den else np.nan

        micro.append(
            dict(
                setting=s,
                model=m,
                condition=c,
                pooled_item_f1=mf(""),
                pooled_relation_f1=mf("_rel") if s in ("DocRED", "SciER", "SciERC") else np.nan,
                valid_n=int(g.valid.sum()),
                nonempty_gold_n=int((g.gold_n > 0).sum()),
                quality_nonempty=g[g.gold_n > 0].quality.mean(),
                latency_n=g.latency.count(),
            )
        )
    save(
        out / "RQ1_quality.csv",
        grouped.merge(
            pd.DataFrame(micro), on=["setting", "model", "condition"], validate="one_to_one"
        ),
    )
    save(
        out / "RQ1_transitions.csv",
        summarize(
            t,
            ["setting", "model", "transition"],
            [
                "both_valid",
                "delta",
                "magnitude",
                "drop",
                "change",
                "schema_break",
                "empty_switches",
                "exact_output_change",
                *DIST,
            ],
        ),
    )
    save(
        out / "RQ1_failures.csv",
        allm[allm.valid == 0]
        .groupby(["setting", "model", "condition", "failure"])
        .size()
        .reset_index(name="n"),
    )
    save(
        out / "RQ1_ablation_quality.csv",
        summarize(
            allm[(allm.split == "evaluation") & allm.k.isin(set(abdf.k))],
            ["setting", "model", "condition"],
            cols,
        ),
    )
    score_changes(t, out / "RQ1_effects.csv", False)
    score_changes(abdf, out / "RQ1_ablation_contrasts.csv", True)
    save(
        out / "likelihood_and_PSS.csv",
        summarize(d, ["setting", "model"], ["valid6", "prosa_style_pss", "pss_partial", *DIST]),
    )
    rq2(t, d, field[field.split == "evaluation"], schemas, out)
    analysis_transfer(adj, out)
    examples_file(db, examples, out / "examples.jsonl")
