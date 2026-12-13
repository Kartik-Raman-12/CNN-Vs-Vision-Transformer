"""Auto-generated research report (roadmap step 7).

``build_report`` turns the saved metrics into ``results/REPORT.md``: setup,
results tables, key findings written from the actual numbers, figure links and
limitations. Re-running notebook 04 refreshes it.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

import pandas as pd

from .config import ProjectPaths
from .experiments import CORRUPTION_LABELS
from .utils import format_duration


def _md_table(headers: list, rows: list) -> str:
    """Markdown table; columns whose cells all start with a digit or sign are right-aligned."""
    def numeric(col):
        return all(str(r[col])[:1].isdigit() or str(r[col])[:1] in "+-" for r in rows)
    align = [" ---: " if rows and numeric(i) else " --- " for i in range(len(headers))]
    out = ["| " + " | ".join(map(str, headers)) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)


def _pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}%"


def _ratio(a: float, b: float) -> str:
    return f"{max(a, b) / max(min(a, b), 1e-12):.1f}x"


def _p(p: float) -> str:
    return f"p = {p:.2g}" if p >= 1e-4 else "p < 0.0001"


def _findings(records, mcnemar, corruption_summary, fgsm, data_eff) -> list[str]:
    a, b = records[0], records[1]
    na, nb = a["display_name"], b["display_name"]
    out = []

    # accuracy
    better, worse = (b, a) if b["accuracy"] >= a["accuracy"] else (a, b)
    gap = 100 * (better["accuracy"] - worse["accuracy"])
    errors = {r["display_name"]: round((1 - r["accuracy"]) * r["n_test"]) for r in (a, b)}
    text = (f"**Accuracy:** {better['display_name']} reaches {_pct(better['accuracy'])} test accuracy vs "
            f"{_pct(worse['accuracy'])} for {worse['display_name']} (+{gap:.2f} pp; "
            f"{errors[better['display_name']]:,} vs {errors[worse['display_name']]:,} misclassified images).")
    if mcnemar:
        sig = "statistically significant" if mcnemar["p_value"] < 0.05 else "not statistically significant"
        text += f" The difference is {sig} (exact McNemar test, {_p(mcnemar['p_value'])})."
    out.append(text)

    # cost
    if a.get("gflops") and b.get("gflops"):
        cheaper = a if a["gflops"] <= b["gflops"] else b
        other = b if cheaper is a else a
        out.append(
            f"**Cost:** {cheaper['display_name']} needs {_ratio(a['gflops'], b['gflops'])} fewer FLOPs "
            f"({cheaper['gflops']:.1f} vs {other['gflops']:.1f} GFLOPs per image) and has "
            f"{_ratio(a['params_m'], b['params_m'])} {'fewer' if cheaper['params_m'] <= other['params_m'] else 'more'} "
            f"parameters ({cheaper['params_m']:.1f}M vs {other['params_m']:.1f}M).")
    faster = a if a["throughput_img_s"] >= b["throughput_img_s"] else b
    slower = b if faster is a else a
    out.append(
        f"**Speed:** on {a.get('timing_device', 'the GPU')} {faster['display_name']} processes "
        f"{faster['throughput_img_s']:,.0f} images/s vs {slower['throughput_img_s']:,.0f} "
        f"({_ratio(a['throughput_img_s'], b['throughput_img_s'])} the throughput); single-image latency "
        f"{a['latency_ms']:.2f} ms ({na}) vs {b['latency_ms']:.2f} ms ({nb}).")

    # per-class
    pc = pd.DataFrame({r["display_name"]: {c: v["f1"] for c, v in r["per_class"].items()} for r in (a, b)})
    diff = (pc[nb] - pc[na]) * 100
    hardest = pc.mean(axis=1).idxmin()
    biggest = diff.abs().idxmax()
    out.append(f"**Per class:** the hardest class (lowest mean F1) is *{hardest}*: "
               f"{_pct(pc.loc[hardest, na], 1)} ({na}) vs {_pct(pc.loc[hardest, nb], 1)} ({nb}); the largest "
               f"gap is on *{biggest}* ({diff[biggest]:+.1f} pp for {nb}).")

    # robustness
    if corruption_summary is not None and {a["model"], b["model"]} <= set(corruption_summary.index):
        sa, sb = corruption_summary.loc[a["model"]], corruption_summary.loc[b["model"]]
        cols = [c for c in corruption_summary.columns if c in CORRUPTION_LABELS.values()]
        gaps = (corruption_summary.loc[b["model"], cols] - corruption_summary.loc[a["model"], cols]) * 100
        widest = gaps.abs().idxmax()
        out.append(
            f"**Corruptions:** mean accuracy over {len(cols)} corruptions at 5 severities is {_pct(sa['mean corrupted'], 1)} "
            f"({na}) vs {_pct(sb['mean corrupted'], 1)} ({nb}); relative robustness (corrupted / clean) "
            f"{sa['relative robustness']:.3f} vs {sb['relative robustness']:.3f}. The widest gap is "
            f"*{widest}* ({gaps[widest]:+.1f} pp for {nb}).")

    # adversarial
    if fgsm is not None and len(fgsm):
        nonzero = sorted(e for e in fgsm["epsilon"].unique() if e > 0)
        if nonzero:
            eps = min(nonzero, key=lambda e: abs(e - 2 / 255))
            acc = fgsm[fgsm["epsilon"] == eps].set_index("model")["accuracy"]
            if {a["model"], b["model"]} <= set(acc.index):
                out.append(f"**Adversarial (FGSM, epsilon = {eps * 255:g}/255):** accuracy falls to "
                           f"{_pct(acc[a['model']], 1)} ({na}) and {_pct(acc[b['model']], 1)} ({nb}).")

    # data efficiency
    if data_eff is not None and len(data_eff):
        smallest = data_eff["fraction"].min()
        share = f"{smallest:.0%}" if smallest >= 0.01 else f"{smallest:.1%}"
        d = data_eff[data_eff["fraction"] == smallest].set_index("model")
        if {a["model"], b["model"]} <= set(d.index):
            out.append(
                f"**Data efficiency:** with {int(d['n_train'].iloc[0]):,} training images ({share} of the "
                f"split) the test accuracy is {_pct(d.loc[a['model'], 'test_acc'], 1)} ({na}) vs "
                f"{_pct(d.loc[b['model'], 'test_acc'], 1)} ({nb}).")
    return out


def build_report(paths: ProjectPaths, records: list, mcnemar: Optional[dict] = None,
                 corruption_summary: Optional[pd.DataFrame] = None, fgsm: Optional[pd.DataFrame] = None,
                 data_eff: Optional[pd.DataFrame] = None, figures: Optional[dict] = None) -> str:
    """Write ``results/REPORT.md`` and return its markdown."""
    lines = ["# CNN vs Vision Transformer on CIFAR-10: results", "",
             f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `notebooks/04_Comparison.ipynb` from the files in "
             "`results/metrics`. Re-run the notebook to refresh._", ""]

    # ---- setup
    lines += ["## Setup", ""]
    lines.append(_md_table(
        ["Model", "Family", "Pretraining", "Params", "GFLOPs", "Input"],
        [[r["display_name"], r["family"], r["pretraining"], f"{r['params_m']:.1f}M",
          f"{r['gflops']:.1f}" if r.get("gflops") else "n/a", f"{r['input_resolution']}x{r['input_resolution']}"]
         for r in records]))
    cfgs = [(r["display_name"], (r.get("training") or {}).get("config") or {}) for r in records]
    if all(c for _, c in cfgs):
        c0 = cfgs[0][1]
        lrs = ", ".join(f"{name} {c['lr']}" for name, c in cfgs)
        lines += ["", f"Shared fine-tuning recipe: SGD (momentum {c0['momentum']}), batch {c0['batch_size']}, "
                  f"{c0['epochs']} epoch{'s' if c0['epochs'] != 1 else ''}, cosine schedule with "
                  f"{c0['warmup_ratio']:.0%} linear warm-up, "
                  f"label smoothing {c0['label_smoothing']}, gradient clipping {c0['grad_clip']}, "
                  f"weight decay {c0['weight_decay']}, mixed precision (fp16) on GPU. Learning rate: {lrs}. "
                  "CIFAR-10 images are augmented at 32x32 (random crop with 4 px padding, horizontal flip), "
                  "then upsampled to 224x224 and normalised with each backbone's pretraining statistics. "
                  f"Model selection uses a stratified {c0.get('max_val_samples') or c0['val_size']:,}-image "
                  "validation split held out from the training images; every number "
                  f"below is on the {records[0]['n_test']:,}-image test set."]

    # ---- findings
    if len(records) >= 2:
        lines += ["", "## Key findings", ""]
        lines += [f"- {f}" for f in _findings(records, mcnemar, corruption_summary, fgsm, data_eff)]

    # ---- performance
    lines += ["", "## 1. Classification performance (test set)", ""]
    rows = []
    for r in records:
        train = r.get("training") or {}
        rows.append([r["display_name"], _pct(r["accuracy"]), _pct(r["precision_macro"]),
                     _pct(r["recall_macro"]), _pct(r["f1_macro"]),
                     train.get("best_epoch", "-"), format_duration(train["train_time_s"]) if train.get("train_time_s") else "-"])
    lines.append(_md_table(["Model", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)",
                            "Best epoch", "Fine-tuning time"], rows))
    if mcnemar and len(records) >= 2:
        lines += ["", f"Agreement on the test set: both right {mcnemar['both_correct']:,}, only "
                  f"{records[0]['display_name']} right {mcnemar['only_a_correct']:,}, only "
                  f"{records[1]['display_name']} right {mcnemar['only_b_correct']:,}, both wrong "
                  f"{mcnemar['both_wrong']:,} (exact McNemar {_p(mcnemar['p_value'])})."]

    # ---- efficiency
    lines += ["", "## 2. Efficiency", ""]
    lines.append(_md_table(
        ["Model", "Params", "GFLOPs / image", "Latency (batch 1)", "Throughput", "Timed on"],
        [[r["display_name"], f"{r['params_m']:.1f}M", f"{r['gflops']:.1f}" if r.get("gflops") else "n/a",
          f"{r['latency_ms']:.2f} ms", f"{r['throughput_img_s']:,.0f} img/s (batch {r['timing_batch_size']})",
          r["timing_device"] + (" (fp16)" if r.get("timing_amp") else "")] for r in records]))

    # ---- per class
    lines += ["", "## 3. Per-class F1", ""]
    pc = pd.DataFrame({r["display_name"]: {c: v["f1"] for c, v in r["per_class"].items()} for r in records})
    lines.append(_md_table(["Class"] + list(pc.columns),
                           [[c] + [_pct(v, 1) for v in pc.loc[c]] for c in pc.index]))

    # ---- robustness
    if corruption_summary is not None:
        lines += ["", "## 4. Robustness to common corruptions", "",
                  "Mean accuracy over severities 1-5 (the same corrupted images for every model):", ""]
        cols = [c for c in corruption_summary.columns if c in CORRUPTION_LABELS.values()]
        name = {r["model"]: r["display_name"] for r in records}
        lines.append(_md_table(
            ["Model", "Clean", "Mean corrupted", "Relative"] + cols,
            [[name.get(m, m), _pct(s["clean"], 1), _pct(s["mean corrupted"], 1),
              f"{s['relative robustness']:.3f}"] + [_pct(s[c], 1) for c in cols]
             for m, s in corruption_summary.iterrows()]))
    if fgsm is not None and len(fgsm):
        lines += ["", "## 5. Adversarial robustness (FGSM, white-box)", ""]
        piv = fgsm.pivot_table(index="model", columns="epsilon", values="accuracy")
        name = {r["model"]: r["display_name"] for r in records}
        lines.append(_md_table(["Model"] + [f"eps {e * 255:g}/255" for e in piv.columns],
                               [[name.get(m, m)] + [_pct(v, 1) for v in row] for m, row in piv.iterrows()]))
    if data_eff is not None and len(data_eff):
        lines += ["", "## 6. Data efficiency", "",
                  f"Test accuracy after fine-tuning on class-balanced subsets ({int(data_eff['steps'].max())} "
                  "optimisation steps per run, same recipe otherwise):", ""]
        piv = data_eff.pivot_table(index="model", columns="n_train", values="test_acc")
        name = {r["model"]: r["display_name"] for r in records}
        lines.append(_md_table(["Model"] + [f"{int(n):,} images" for n in piv.columns],
                               [[name.get(m, m)] + [_pct(v, 1) for v in row] for m, row in piv.iterrows()]))

    # ---- figures
    if figures:
        lines += ["", "## Figures", ""]
        for title, path in figures.items():
            if path is not None and os.path.exists(path):
                rel = os.path.relpath(path, paths.results).replace(os.sep, "/")
                lines += [f"**{title}**", "", f"![{title}]({rel})", ""]

    # ---- limitations
    pretraining = {r["display_name"]: r["pretraining"] for r in records}
    lines += ["", "## Limitations", ""]
    if len(set(pretraining.values())) > 1:
        lines.append("- **Different pretraining data** ("
                     + "; ".join(f"{k}: {v}" for k, v in pretraining.items())
                     + "). Part of any gap may come from data rather than architecture. For a matched comparison, "
                       "set the ViT checkpoint to `vit_base_patch16_224.augreg_in1k` in notebook 03.")
    lines += [
        "- **Upsampled inputs:** CIFAR-10 images are 32x32 and are upsampled to 224x224, so neither model sees "
        "real high-resolution detail; conclusions may not transfer to native high-resolution datasets.",
        "- **One run per model:** run-to-run variance is not measured; repeat with a few seeds before reading "
        "much into small gaps.",
        "- **Shared, short recipe:** both models use the same schedule and only the learning rate differs; "
        "neither is tuned to its best possible accuracy.",
        "- **Timings are hardware-specific:** latency and throughput depend on the GPU, batch size, precision "
        "and library versions; compare them only within one run.",
        "- **Explanations are qualitative:** Grad-CAM and Attention Rollout are different methods, so their "
        "maps can be compared by eye but not as numbers.",
    ]
    markdown = "\n".join(lines) + "\n"
    (paths.results / "REPORT.md").write_text(markdown)
    return markdown
