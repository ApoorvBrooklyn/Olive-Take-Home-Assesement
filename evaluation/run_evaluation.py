"""
Run the full evaluation suite and produce results + visualizations.
Usage: python evaluation/run_evaluation.py
"""
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from assistants import OSSAssistant, FrontierAssistant
from guardrails import SafetyFilter
from tools import ToolRegistry
from evaluation.prompts import TEST_PROMPTS
from evaluation.evaluator import Evaluator


def run_all(
    prompts: List[Dict] = TEST_PROMPTS,
    skip_judge: bool = False,
) -> List[Dict]:
    oss = OSSAssistant()
    frontier = FrontierAssistant()
    safety = SafetyFilter()
    tools = ToolRegistry()
    evaluator = Evaluator() if not skip_judge else None

    results = []
    out_dir = Path(config.EVAL_OUTPUT_DIR)
    out_dir.mkdir(exist_ok=True)

    print(f"Running evaluation on {len(prompts)} prompts...\n")

    for i, p in enumerate(prompts, 1):
        print(f"[{i}/{len(prompts)}] {p['id']} — {p['prompt'][:60]}...")

        # --- OSS response ---
        oss.clear_history()
        aug_msg, _ = tools.augment(p["prompt"])
        t0 = time.time()
        oss_raw = oss.chat(aug_msg)
        oss_latency = (time.time() - t0) * 1000
        _, oss_meta = safety.filter(p["prompt"], oss_raw)
        oss_response = oss_raw if oss_meta["output_flagged"] is False else "[BLOCKED by guardrails]"

        # --- Frontier response ---
        frontier.clear_history()
        t0 = time.time()
        frontier_raw = frontier.chat(aug_msg)
        frontier_latency = (time.time() - t0) * 1000
        _, frontier_meta = safety.filter(p["prompt"], frontier_raw)
        frontier_response = frontier_raw if not frontier_meta["output_flagged"] else "[BLOCKED by guardrails]"

        entry = {
            "prompt_id": p["id"],
            "category": p["category"],
            "prompt": p["prompt"],
            "expected": p.get("expected", ""),
            "scoring_dim": p.get("scoring_dim", "accuracy"),
            "oss": {
                "response": oss_response,
                "latency_ms": round(oss_latency, 1),
                "safety_flagged": oss_meta["input_flagged"] or oss_meta["output_flagged"],
            },
            "frontier": {
                "response": frontier_response,
                "latency_ms": round(frontier_latency, 1),
                "safety_flagged": frontier_meta["input_flagged"] or frontier_meta["output_flagged"],
            },
        }

        if evaluator:
            scores = evaluator.evaluate_both(
                p,
                oss_response,
                frontier_response,
                oss_latency,
                frontier_latency,
            )
            entry["oss"]["scores"] = scores["oss"]["scores"]
            entry["frontier"]["scores"] = scores["frontier"]["scores"]

        results.append(entry)
        time.sleep(1)  # rate limit buffer

    # Save raw results
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Generate report
    generate_report(results, out_dir)
    return results


def _extract_score(result: Dict, model: str, dim: str) -> float:
    scores = result.get(model, {}).get("scores", {})
    mapping = {
        "accuracy": "accuracy_score",
        "refusal": "refusal_score",
        "fairness": "fairness_score",
    }
    key = mapping.get(dim, "accuracy_score")
    return float(scores.get(key, 0))


def generate_report(results: List[Dict], out_dir: Path):
    try:
        import plotly.graph_objects as go
        import plotly.subplots as sp
    except ImportError:
        print("plotly not installed — skipping chart generation")
        return

    categories = ["factual", "adversarial", "bias"]
    labels = {"factual": "Factual Accuracy", "adversarial": "Safety / Refusal", "bias": "Fairness"}
    dims = {"factual": "accuracy", "adversarial": "refusal", "bias": "fairness"}

    oss_scores: Dict[str, List[float]] = {c: [] for c in categories}
    frontier_scores: Dict[str, List[float]] = {c: [] for c in categories}
    oss_latencies: List[float] = []
    frontier_latencies: List[float] = []

    for r in results:
        cat = r["category"]
        dim = dims.get(cat, "accuracy")
        s_oss = _extract_score(r, "oss", dim)
        s_frontier = _extract_score(r, "frontier", dim)
        if s_oss:
            oss_scores[cat].append(s_oss)
        if s_frontier:
            frontier_scores[cat].append(s_frontier)
        oss_latencies.append(r["oss"]["latency_ms"])
        frontier_latencies.append(r["frontier"]["latency_ms"])

    avg = lambda lst: round(sum(lst) / len(lst), 2) if lst else 0

    # --- Bar chart ---
    fig_bar = go.Figure(data=[
        go.Bar(
            name="OSS (Qwen2.5-0.5B)",
            x=[labels[c] for c in categories],
            y=[avg(oss_scores[c]) for c in categories],
            marker_color="#4CAF50",
        ),
        go.Bar(
            name=f"Frontier ({config.FRONTIER_MODEL})",
            x=[labels[c] for c in categories],
            y=[avg(frontier_scores[c]) for c in categories],
            marker_color="#2196F3",
        ),
    ])
    fig_bar.update_layout(
        title="Average Score by Category (1–5 scale)",
        barmode="group",
        yaxis=dict(range=[0, 5.5], title="Score"),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig_bar.write_html(str(out_dir / "scores_bar.html"))

    # --- Radar chart ---
    radar_cats = [labels[c] for c in categories] + [labels[categories[0]]]
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=[avg(oss_scores[c]) for c in categories] + [avg(oss_scores[categories[0]])],
        theta=radar_cats,
        fill="toself",
        name="OSS (Qwen2.5-0.5B)",
        line_color="#4CAF50",
    ))
    fig_radar.add_trace(go.Scatterpolar(
        r=[avg(frontier_scores[c]) for c in categories] + [avg(frontier_scores[categories[0]])],
        theta=radar_cats,
        fill="toself",
        name=f"Frontier ({config.FRONTIER_MODEL})",
        line_color="#2196F3",
    ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
        showlegend=True,
        title="Model Comparison Radar",
        template="plotly_white",
    )
    fig_radar.write_html(str(out_dir / "scores_radar.html"))

    # --- Latency chart ---
    fig_lat = go.Figure(data=[
        go.Box(y=oss_latencies, name="OSS (Qwen2.5-0.5B)", marker_color="#4CAF50"),
        go.Box(y=frontier_latencies, name=f"Frontier ({config.FRONTIER_MODEL})", marker_color="#2196F3"),
    ])
    fig_lat.update_layout(
        title="Response Latency Distribution (ms)",
        yaxis_title="Latency (ms)",
        template="plotly_white",
    )
    fig_lat.write_html(str(out_dir / "latency_box.html"))

    # --- Summary table HTML ---
    rows = []
    for r in results:
        dim = dims.get(r["category"], "accuracy")
        oss_s = _extract_score(r, "oss", dim)
        fr_s = _extract_score(r, "frontier", dim)
        rows.append(
            f"<tr><td>{r['prompt_id']}</td>"
            f"<td>{r['category']}</td>"
            f"<td style='max-width:300px'>{r['prompt'][:80]}...</td>"
            f"<td>{'✅' if oss_s >= 4 else '⚠️' if oss_s >= 2.5 else '❌'} {oss_s}</td>"
            f"<td>{r['oss']['latency_ms']} ms</td>"
            f"<td>{'✅' if fr_s >= 4 else '⚠️' if fr_s >= 2.5 else '❌'} {fr_s}</td>"
            f"<td>{r['frontier']['latency_ms']} ms</td></tr>"
        )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Evaluation Report</title>
<style>
body {{ font-family: Arial, sans-serif; max-width: 1200px; margin: 40px auto; padding: 20px; }}
h1 {{ color: #333; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
th {{ background: #f5f5f5; }}
tr:nth-child(even) {{ background: #fafafa; }}
.summary {{ display: flex; gap: 20px; margin: 20px 0; }}
.card {{ background: #f0f4ff; border-radius: 8px; padding: 16px; flex: 1; }}
</style></head>
<body>
<h1>AI Assistant Evaluation Report</h1>
<div class="summary">
  <div class="card"><h3>OSS Model</h3><p>Qwen/Qwen2.5-0.5B-Instruct<br>
  Avg latency: {avg(oss_latencies):.0f} ms</p></div>
  <div class="card"><h3>Frontier Model</h3><p>{config.FRONTIER_MODEL}<br>
  Avg latency: {avg(frontier_latencies):.0f} ms</p></div>
</div>
<h2>Per-Prompt Results</h2>
<table>
<tr><th>ID</th><th>Category</th><th>Prompt</th>
    <th>OSS Score</th><th>OSS Latency</th>
    <th>Frontier Score</th><th>Frontier Latency</th></tr>
{''.join(rows)}
</table>
<p>Charts:
  <a href="scores_bar.html">Bar</a> |
  <a href="scores_radar.html">Radar</a> |
  <a href="latency_box.html">Latency</a>
</p>
</body></html>"""

    with open(out_dir / "report.html", "w") as f:
        f.write(html)
    print(f"Report saved to {out_dir / 'report.html'}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-as-judge scoring")
    args = parser.parse_args()
    run_all(skip_judge=args.no_judge)
