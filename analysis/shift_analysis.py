#!/usr/bin/env python3
"""Window-start shift on repeated data: best loss per (setting, cut mode, epochs) and the epochs of identical windows
that cost the same loss.

    python3 analysis/shift_analysis.py [pack]

Reads runs/reused/rows.jsonl (rows copied from repeated-data-lr-starter), runs/new.jsonl and runs/check.jsonl.
Each point keeps its lowest-loss learning rate. Writes runs/summary.json, figs/fig1_main.png, figs/fig2_control.png.
"""
import json, math, os, sys, collections

PACK = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SET = {(40, 2, 32, 16, 246): "D", (40, 2, 64, 8, 246): "A", (40, 2, 128, 4, 246): "F",
       (48, 3, 128, 16, 488): "B", (64, 3, 128, 16, 488): "C"}
DESC = {"D": "window 32, 0.13M params, 126k tokens", "A": "window 64, 0.13M params, 126k tokens",
        "F": "window 128, 0.13M params, 126k tokens", "B": "window 128, 0.18M params, 1M tokens",
        "C": "window 128, 0.29M params, 1M tokens"}
MODE = {0: "same windows", 1: "new cut each epoch", 2: "two cuts"}


def load():
    rows = []
    for f in ("runs/reused/rows.jsonl", "runs/check.jsonl", "runs/new.jsonl"):
        p = os.path.join(PACK, f)
        if not os.path.exists(p):
            continue
        for l in open(p):
            if not l.strip():
                continue
            r = json.loads(l)
            k = r.get("config", {})
            key = (k.get("d"), k.get("layers"), k.get("seq"), k.get("batch"), k.get("steps"))
            if key not in SET or not k.get("unique_tokens") or r.get("val_loss") is None or r.get("diverged"):
                continue
            total = k["steps"] * k["batch"] * k["seq"]
            E = round(total / k["unique_tokens"], 1)
            rows.append(dict(s=SET[key], mode=int(k.get("repeat_shift") or 0), E=E, lr=k["lr"], loss=r["val_loss"],
                             params=r.get("params"), sec=r.get("seconds"), wd=float(k.get("wd") or 0)))
    return rows


def best_points(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["s"], r["mode"], r["E"])].append(r)
    out = {}
    for key, rs in g.items():
        lrs = sorted({r["lr"] for r in rs})
        b = min(rs, key=lambda r: r["loss"])
        out[key] = dict(loss=b["loss"], lr=b["lr"], n=len(rs), params=b["params"],
                        edge=len(lrs) > 1 and b["lr"] in (lrs[0], lrs[-1]) and not (key[2] == 1.0))
    return out


def same_cost_epochs(curve, L):
    """Epochs of identical windows with loss L, by linear interpolation of loss in log epochs."""
    pts = sorted(curve.items())
    for (e0, l0), (e1, l1) in zip(pts, pts[1:]):
        if l0 <= L <= l1 and l1 > l0:
            f = (L - l0) / (l1 - l0)
            return math.exp(math.log(e0) + f * (math.log(e1) - math.log(e0)))
    return None


def main():
    allrows = load()
    rows = [r for r in allrows if r["wd"] == 0]
    P = best_points(rows)
    summary = {"settings": {}, "n_rows": len(rows)}
    for s in "DAFBC":
        ns = {E: v["loss"] for (ss, m, E), v in P.items() if ss == s and m == 0}
        if 1.0 not in ns:
            continue
        L1 = ns[1.0]
        S = {"desc": DESC[s], "params": next(v["params"] for (ss, m, E), v in P.items() if ss == s), "fresh_loss": L1,
             "modes": {}}
        for m in (0, 1, 2):
            pts = sorted((E, v) for (ss, mm, E), v in P.items() if ss == s and mm == m)
            if not pts:
                continue
            lst = []
            for E, v in pts:
                d = dict(E=E, loss=round(v["loss"], 5), excess=round(v["loss"] - L1, 4), lr=v["lr"], n=v["n"],
                         edge=v["edge"])
                if m and E > 1:
                    eq = same_cost_epochs(ns, v["loss"])
                    if eq:
                        d["same_cost_epochs"] = round(eq, 2)
                        d["epochs_gained"] = round(E - eq, 2)
                        d["worth"] = round(E / eq, 3)
                lst.append(d)
            S["modes"][MODE[m]] = lst
        summary["settings"][s] = S
    # weight decay baseline (Muon decoupled weight decay, window 64): best loss over lr and wd per arm
    wdt = {}
    for E in (8.0, 12.0):
        for m in (0, 1):
            rs = [r for r in allrows if r["s"] == "A" and r["E"] == E and r["mode"] == m]
            if not any(r["wd"] for r in rs):
                continue
            row = {}
            for wd in sorted({r["wd"] for r in rs}):
                b = min((r for r in rs if r["wd"] == wd), key=lambda r: r["loss"])
                row[f"{wd:g}"] = dict(loss=round(b["loss"], 5), lr=b["lr"])
            wdt[f"E{E:g} {MODE[m]}"] = row
    summary["weight_decay"] = wdt
    os.makedirs(os.path.join(PACK, "runs"), exist_ok=True)
    json.dump(summary, open(os.path.join(PACK, "runs", "summary.json"), "w"), indent=1)
    for s, S in summary["settings"].items():
        print(f"== {s}: {S['desc']}  fresh loss {S['fresh_loss']:.4f}")
        for m, lst in S["modes"].items():
            print("  ", m, " ".join(f"E{d['E']:g}:{d['excess']:+.3f}" + (f"(={d['same_cost_epochs']:.1f})" if 'same_cost_epochs' in d else "")
                                    + ("!" if d["edge"] else "") for d in lst))
    for k, v in summary["weight_decay"].items():
        print("  wd", k, {w: d["loss"] for w, d in v.items()})
    plot(summary)


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    col = {"D": "#7fb3d5", "A": "#2e86c1", "F": "#1b4f72", "B": "#e59866", "C": "#a04000"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for s in "DAFBC":
        S = summary["settings"].get(s)
        if not S:
            continue
        for m, ls, mk in (("same windows", "--", "o"), ("new cut each epoch", "-", "s")):
            lst = [d for d in S["modes"].get(m, []) if d["E"] <= 16]
            if not lst:
                continue
            E = [d["E"] for d in lst]
            y = [d["excess"] for d in lst]
            ax[0].plot(E, y, ls, marker=mk, ms=3.5, color=col[s], lw=1.4,
                       label=f"{S['desc']}" if m == "new cut each epoch" else None)
        lst = [d for d in S["modes"].get("new cut each epoch", []) if "same_cost_epochs" in d]
        if lst:
            ax[1].plot([d["E"] for d in lst], [d["epochs_gained"] for d in lst], "-s", ms=4, color=col[s], lw=1.6,
                       label=S["desc"])
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks([1, 2, 4, 8, 16]); ax[0].set_xticklabels(["1", "2", "4", "8", "16"])
    ax[0].set_xlabel("epochs over the same text (fixed total training tokens)")
    ax[0].set_ylabel("loss above fresh text (nats)")
    ax[0].set_title("(a) solid: new cut each epoch; dashed: same windows", fontsize=9)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xticks([2, 4, 8, 16]); ax[1].set_xticklabels(["2", "4", "8", "16"])
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set_xlabel("epochs over the same text, new cut each epoch")
    ax[1].set_ylabel("epochs gained")
    ax[1].set_title("(b) epochs minus same-window epochs of equal loss", fontsize=9)
    ax[1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(PACK, "figs", "fig1_main.png"), dpi=150)
    # Figure 2: (a) control with two cuts, window 64; (b) weight decay baseline
    S = summary["settings"].get("A")
    if S and "two cuts" in S["modes"]:
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
        a = ax[0]
        for m, c, mk in (("same windows", "#7f8c8d", "o"), ("two cuts", "#d4ac0d", "^"), ("new cut each epoch", "#2e86c1", "s")):
            lst = [d for d in S["modes"][m] if d["E"] <= 16]
            a.plot([d["E"] for d in lst], [d["excess"] for d in lst], "-", marker=mk, ms=4, color=c, label=m)
        a.set_xscale("log", base=2); a.set_xticks([1, 2, 4, 8, 16]); a.set_xticklabels(["1", "2", "4", "8", "16"])
        a.set_xlabel("epochs over the same text"); a.set_ylabel("loss above fresh text (nats)")
        a.set_title("(a) two cuts give the full gain", fontsize=9)
        a.legend(frameon=False, fontsize=7)
        a = ax[1]
        W = summary.get("weight_decay", {})
        for k, c, ls in (("E8 same windows", "#7f8c8d", "--"), ("E8 new cut each epoch", "#2e86c1", "--"),
                         ("E12 same windows", "#7f8c8d", "-"), ("E12 new cut each epoch", "#2e86c1", "-")):
            if k not in W:
                continue
            ws = sorted(W[k], key=float)
            x = [max(float(w), 0.3) for w in ws]
            a.plot(x, [W[k][w]["loss"] for w in ws], ls, marker="o", ms=3.5, color=c, label=k.replace("E8", "8 epochs,").replace("E12", "12 epochs,"))
        a.set_xscale("log"); a.set_xticks([0.3, 1, 3, 10, 30, 100]); a.set_xticklabels(["0", "1", "3", "10", "30", "100"])
        a.set_xlabel("Muon weight decay (best lr at each)"); a.set_ylabel("validation loss (nats)")
        a.set_title("(b) tuned weight decay closes the gap", fontsize=9)
        a.legend(frameon=False, fontsize=6.5)
        fig.tight_layout()
        fig.savefig(os.path.join(PACK, "figs", "fig2_control.png"), dpi=150)


if __name__ == "__main__":
    main()
