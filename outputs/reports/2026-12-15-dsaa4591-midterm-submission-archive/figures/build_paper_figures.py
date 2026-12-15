#!/usr/bin/env python3
"""
Generate publication-grade NeurIPS/ICML/ACL vector PDF figures for the Main Report:
  - fig1_protocol.pdf (454 pt x 144 pt = exact 16.0 cm A4 textwidth)
  - fig2_regimes.pdf  (454 pt x 214 pt = exact 16.0 cm A4 textwidth)
All empirical numbers in Figure 2 are read directly from T-064 preview-free JSON.
Uses inline <svg> -> WKWebView.createPDF so vector paths & Times New Roman glyphs
embed cleanly at 1:1 physical point size in LaTeX.
"""
import os
import json
import shutil
import subprocess
from pathlib import Path

JSON_PATH = (
    Path(__file__).resolve().parents[2]
    / "2026-12-14-t064-nosandbox-2x2-scaling"
    / "t064_nosandbox_2x2_scaling_summary.json"
)
TMP = Path(os.environ.get("MIDTERM_BUILD_TMP", str(Path(__file__).resolve().parent / "_build_tmp")))
LB = TMP / "latex_build"
SVG_TO_PDF = TMP / "svg_to_pdf"

TIERS = [
    ("qwen3.5-0.8b", "0.8B"),
    ("qwen3.5-2b", "2B"),
    ("qwen3.5-4b", "4B"),
    ("qwen3.5-9b", "9B"),
    ("qwen3.5-35b-a3b-awq", "35B-A3B"),
    ("qwen3.5-27b-awq", "27B"),
]

ARMS = [
    "N0",
    "SelfExam1-SelfMT-NoSandbox",
    "SelfExam1-JevMT-NoSandbox",
    "JevExam1-SelfMT-NoSandbox",
    "JevExam1-JevMT-NoSandbox",
]


def wrap_inline_svg_html(svg_str: str, w: int, h: int) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>*{{margin:0;padding:0;box-sizing:border-box;}}"
        f"html,body{{width:{w}px;height:{h}px;overflow:hidden;background:#FFFFFF;}}"
        f"svg{{display:block;width:{w}px;height:{h}px;}}</style></head>"
        f"<body>{svg_str}</body></html>"
    )


def build_fig1_svg() -> tuple[str, int, int]:
    """TikZ-style pure academic block diagram of the 3-stage Prefix-Continuation protocol."""
    W, H = 454, 144
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="'Times New Roman', Times, serif">
  <defs>
    <marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7.2 4 L 0.5 7 z" fill="#1F2937"/>
    </marker>
    <marker id="arr-muted" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7.2 4 L 0.5 7 z" fill="#2A7F62"/>
    </marker>
  </defs>
  <rect width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- Stage dashed containers (clean academic framing, no filled cards) -->
  <rect x="66" y="16" width="104" height="114" rx="2" fill="none" stroke="#94A3B8" stroke-width="0.65" stroke-dasharray="3,2"/>
  <text x="118" y="11" text-anchor="middle" font-size="8.4" font-weight="700" fill="#111827">Stage I: Isolated Entry (<tspan font-style="italic">f</tspan><tspan font-size="6" dy="1.8">I</tspan><tspan dy="-1.8">)</tspan></text>

  <rect x="178" y="16" width="66" height="86" rx="2" fill="none" stroke="#94A3B8" stroke-width="0.65" stroke-dasharray="3,2"/>
  <text x="211" y="11" text-anchor="middle" font-size="8.4" font-weight="700" fill="#111827">Stage II (<tspan font-style="italic">f</tspan><tspan font-size="6" dy="1.8">II</tspan><tspan dy="-1.8">)</tspan></text>

  <rect x="252" y="16" width="144" height="82" rx="2" fill="none" stroke="#94A3B8" stroke-width="0.65" stroke-dasharray="3,2"/>
  <text x="324" y="11" text-anchor="middle" font-size="8.4" font-weight="700" fill="#111827">Stage III: Prefix Lock &amp; Arbitration (<tspan font-style="italic">f</tspan><tspan font-size="6" dy="1.8">III</tspan><tspan dy="-1.8">)</tspan></text>

  <!-- Left Input Box -->
  <rect x="2" y="50" width="52" height="50" rx="2" fill="#FFFFFF" stroke="#111827" stroke-width="0.85"/>
  <text x="28" y="65" text-anchor="middle" font-size="8.2" font-weight="700" fill="#111827">State <tspan font-style="italic">s</tspan><tspan font-size="6" dy="1.8">t</tspan></text>
  <text x="28" y="77" text-anchor="middle" font-size="7.4" fill="#374151">&amp; <tspan font-style="italic">K</tspan> tool</text>
  <text x="28" y="87" text-anchor="middle" font-size="7.4" fill="#374151">schemas</text>
  <text x="28" y="96" text-anchor="middle" font-size="6.8" font-style="italic" fill="#64748B">(append-only)</text>

  <!-- Split lines from Input to Stage I -->
  <path d="M 54 75 H 61 V 45 H 71" fill="none" stroke="#1F2937" stroke-width="0.8" marker-end="url(#arr)"/>
  <path d="M 61 75 V 104 H 71" fill="none" stroke="#1F2937" stroke-width="0.8" marker-end="url(#arr)"/>

  <!-- Stage I Top: SLM Executor E -->
  <rect x="72" y="24" width="92" height="42" rx="2" fill="#F8FAFC" stroke="#334155" stroke-width="0.8"/>
  <text x="118" y="36" text-anchor="middle" font-size="8.2" font-weight="700" fill="#111827">SLM Executor (<tspan font-style="italic">E</tspan>)</text>
  <text x="118" y="47" text-anchor="middle" font-family="'Courier New', monospace" font-size="6.8" fill="#334155">tool_choice="auto"</text>
  <text x="118" y="59" text-anchor="middle" font-size="7.8" fill="#111827">→ <tspan font-style="italic">a</tspan><tspan font-size="5.8" dy="1.8">0</tspan><tspan dy="-1.8"> = (</tspan><tspan font-style="italic">φ</tspan><tspan font-size="5.8" dy="1.8">0</tspan><tspan dy="-1.8">, </tspan><tspan font-style="italic">θ</tspan><tspan font-size="5.8" dy="1.8">0</tspan><tspan dy="-1.8">)</tspan></text>

  <!-- Stage I Bottom: System-1 Judge J -->
  <rect x="72" y="80" width="92" height="45" rx="2" fill="#F3F6FB" stroke="#1E3A8A" stroke-width="0.8"/>
  <text x="118" y="92" text-anchor="middle" font-size="8.2" font-weight="700" fill="#1E3A8A">System-1 Judge (<tspan font-style="italic">J</tspan>)</text>
  <text x="118" y="102.5" text-anchor="middle" font-size="7.1" font-style="italic" fill="#334155">Isolated (0 chars of a₀)</text>
  <text x="118" y="112.5" text-anchor="middle" font-size="7.6" fill="#111827">→ <tspan font-style="italic">q</tspan><tspan font-size="5.8" dy="1.8">t</tspan><tspan dy="-1.8">(</tspan><tspan font-style="italic">φ</tspan><tspan>) over </tspan><tspan font-style="italic">A</tspan><tspan font-size="5.8" dy="1.8">t</tspan></text>
  <text x="118" y="121.5" text-anchor="middle" font-size="6.8" fill="#475569">(0 arg tokens)</text>

  <!-- Merge lines from Stage I into Stage II -->
  <path d="M 164 45 H 173 V 75 H 183" fill="none" stroke="#1F2937" stroke-width="0.8" marker-end="url(#arr)"/>
  <path d="M 164 104 H 173 V 75" fill="none" stroke="#1F2937" stroke-width="0.8"/>

  <!-- Stage II: Confidence-Cliff Gate -->
  <rect x="184" y="54" width="54" height="42" rx="2" fill="#FFFDF7" stroke="#92400E" stroke-width="0.8"/>
  <text x="211" y="66" text-anchor="middle" font-size="8.1" font-weight="700" fill="#78350F">Cliff Gate</text>
  <text x="211" y="77" text-anchor="middle" font-size="7.4" fill="#1F2937"><tspan font-style="italic">φ</tspan><tspan font-size="5.5" dy="1.5">0</tspan><tspan dy="-1.5"> vs. </tspan><tspan font-style="italic">q</tspan><tspan font-size="5.5" dy="1.5">t</tspan><tspan dy="-1.5">(</tspan><tspan font-style="italic">φ</tspan><tspan>)</tspan></text>
  <text x="211" y="88" text-anchor="middle" font-size="7.0" font-style="italic" fill="#64748B">agree / flat?</text>

  <!-- Top branch: Confident disagreement -> Stage III -->
  <path d="M 211 54 V 44 H 257" fill="none" stroke="#1F2937" stroke-width="0.8" marker-end="url(#arr)"/>
  <text x="232" y="39" text-anchor="middle" font-size="6.9" font-style="italic" fill="#111827" paint-order="stroke" stroke="#FFFFFF" stroke-width="2.5">Disagree (<tspan font-style="italic">E</tspan><tspan font-size="5.2" dy="1.4">t</tspan><tspan dy="-1.4">≠∅)</tspan></text>

  <!-- Bottom branch: Fast-pass directly to Output -->
  <path d="M 211 96 V 119 H 403" fill="none" stroke="#2A7F62" stroke-width="0.85" marker-end="url(#arr-muted)"/>
  <text x="307" y="114.5" text-anchor="middle" font-size="6.9" font-style="italic" fill="#1E5E49">Agree or flat prior (78% fast-pass; <tspan font-style="italic">E</tspan><tspan font-size="5.2" dy="1.4">t</tspan><tspan dy="-1.4"> = ∅, 0 regen) → adopt </tspan><tspan font-style="italic">a</tspan><tspan font-size="5.2" dy="1.4">0</tspan></text>

  <!-- Stage III Left: FSM Prefix-Pinned Continuation (E) -->
  <rect x="258" y="24" width="68" height="66" rx="2" fill="#F8FAFC" stroke="#334155" stroke-width="0.8"/>
  <text x="292" y="35.5" text-anchor="middle" font-size="8.0" font-weight="700" fill="#111827">Prefix Lock (<tspan font-style="italic">E</tspan>)</text>
  <text x="292" y="46.5" text-anchor="middle" font-family="'Courier New', monospace" font-size="6.7" fill="#1E3A8A">tool_choice=φ</text>
  <text x="292" y="57.5" text-anchor="middle" font-size="7.4" fill="#1F2937">Continues <tspan font-style="italic">θ̂</tspan><tspan font-size="5.4" dy="1.5">φ</tspan></text>
  <text x="292" y="68" text-anchor="middle" font-size="7.1" fill="#374151">on untouched <tspan font-style="italic">s</tspan><tspan font-size="5.3" dy="1.4">t</tspan></text>
  <text x="292" y="79" text-anchor="middle" font-size="6.7" font-style="italic" fill="#475569">100% compliance</text>
  <text x="292" y="86.5" text-anchor="middle" font-size="6.7" font-style="italic" fill="#475569">&amp; KV-cache reuse</text>

  <!-- Arrow Lock -> Arbitration -->
  <path d="M 326 57 H 334" fill="none" stroke="#1F2937" stroke-width="0.8" marker-end="url(#arr)"/>

  <!-- Stage III Right: Unlabeled Arbitration (J) -->
  <rect x="335" y="24" width="56" height="66" rx="2" fill="#F3F6FB" stroke="#1E3A8A" stroke-width="0.8"/>
  <text x="363" y="35.5" text-anchor="middle" font-size="8.0" font-weight="700" fill="#1E3A8A">Arbitrate (<tspan font-style="italic">J</tspan>)</text>
  <text x="363" y="47.5" text-anchor="middle" font-size="7.3" fill="#1F2937">Retain <tspan font-style="italic">a</tspan><tspan font-size="5.4" dy="1.5">0</tspan></text>
  <text x="363" y="58.5" text-anchor="middle" font-size="7.2" fill="#1F2937">shuffle <tspan font-style="italic">π</tspan><tspan font-size="5.3" dy="1.5">t</tspan><tspan dy="-1.5">(</tspan><tspan font-style="italic">C</tspan><tspan font-size="5.3" dy="1.5">t</tspan><tspan dy="-1.5">)</tspan></text>
  <text x="363" y="69.5" text-anchor="middle" font-size="6.9" font-style="italic" fill="#475569">(unlabeled)</text>
  <text x="363" y="82" text-anchor="middle" font-size="7.8" font-weight="700" fill="#1E3A8A">→ pick <tspan font-style="italic">a</tspan>*</text>

  <!-- Arrow Arbitration -> Output -->
  <path d="M 391 57 H 403" fill="none" stroke="#1F2937" stroke-width="0.8" marker-end="url(#arr)"/>

  <!-- Right Output Box -->
  <rect x="404" y="44" width="48" height="80" rx="2" fill="#FFFFFF" stroke="#111827" stroke-width="0.85"/>
  <text x="428" y="67" text-anchor="middle" font-size="8.0" font-weight="700" fill="#111827">Output</text>
  <text x="428" y="79" text-anchor="middle" font-size="8.2" font-style="italic" fill="#111827">a<tspan font-size="5.8" dy="1.8" font-style="normal">t</tspan></text>
  <text x="428" y="92" text-anchor="middle" font-size="7.5" fill="#374151">∈ &#123;<tspan font-style="italic">a</tspan><tspan font-size="5.4" dy="1.4">0</tspan><tspan dy="-1.4">, </tspan><tspan font-style="italic">a</tspan>*&#125;</text>
  <text x="428" y="106" text-anchor="middle" font-size="6.7" font-style="italic" fill="#64748B">to env.</text>

  <!-- Clean frameless bottom legend -->
  <rect x="115" y="135.5" width="8.5" height="6.5" rx="1" fill="#F8FAFC" stroke="#334155" stroke-width="0.75"/>
  <text x="127" y="141.0" font-size="7.4" fill="#374151">Frozen SLM Executor (<tspan font-style="italic">E</tspan>)</text>
  <rect x="228" y="135.5" width="8.5" height="6.5" rx="1" fill="#F3F6FB" stroke="#1E3A8A" stroke-width="0.75"/>
  <text x="240" y="141.0" font-size="7.4" fill="#374151">System-1 Judge (<tspan font-style="italic">J</tspan>, 0 arg tokens)</text>
</svg>"""
    return svg, W, H


def build_fig2_svg(data: dict) -> tuple[str, int, int]:
    """Matplotlib/NeurIPS-style clean vector statistical figure for 6-scale 2x2 results."""
    W, H = 454, 214
    cohorts = data["cohorts_nosandbox"]
    contrasts = data["contrasts_nosandbox"]
    inter = data["interactions_2x2_nosandbox"]["bfcl_600"]

    group_cx = [65.0, 134.5, 204.0, 273.5, 343.0, 412.5]
    bar_w = 9.6
    bar_gap = 1.6
    # 5 bars centered around cx: offsets for left edge
    total_gw = 5 * bar_w + 4 * bar_gap  # 54.4
    bar_offs = [-total_gw / 2 + i * (bar_w + bar_gap) for i in range(5)]

    # Muted academic publication palette (ColorBrewer Blues/Greys)
    arm_styles = [
        ("#E2E8F0", "#475569", "Standalone"),
        ("#94A3B8", "#334155", "[Self, Self]"),
        ("#8AB4D8", "#1E3A5F", "[Self, Jev] (Arb.)"),
        ("#4A7BB7", "#1E3A5F", "[Jev, Self] (Nom.)"),
        ("#1E3A8A", "#0F172A", "[Jev, Jev] (Both)"),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="\'Times New Roman\', Times, serif">',
        f'  <rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    # ---------------- PANEL (a) ----------------
    lines.append('  <text x="28" y="10" font-size="8.8" font-weight="700" fill="#111827">(a) End-to-end multi-turn accuracy across six Qwen3.5 executor scales (%)</text>')

    # Compact horizontal frameless legend
    leg_xs = [36, 98, 160, 240, 326]
    for i, (fill, stroke, lbl) in enumerate(arm_styles):
        lx = leg_xs[i]
        lines.append(f'  <rect x="{lx}" y="15.5" width="7.5" height="6.0" fill="{fill}" stroke="{stroke}" stroke-width="0.45"/>')
        lines.append(f'  <text x="{lx+10.0}" y="21.0" font-size="7.5" fill="#1F2937">{lbl}</text>')

    y0_a = 100.0
    sc_a = 0.78  # 0..65% -> 100..49.3 (plenty of headroom below y=32.5 regime labels)

    # Horizontal gridlines & ticks (despined top/right)
    for pct in [0, 20, 40, 60]:
        y = y0_a - pct * sc_a
        if pct > 0:
            lines.append(f'  <line x1="28" y1="{y:.2f}" x2="448" y2="{y:.2f}" stroke="#E5E7EB" stroke-width="0.45"/>')
        lines.append(f'  <line x1="25.5" y1="{y:.2f}" x2="28" y2="{y:.2f}" stroke="#111827" stroke-width="0.65"/>')
        lines.append(f'  <text x="23.5" y="{y+2.5:.2f}" text-anchor="end" font-size="7.5" fill="#1F2937">{pct}</text>')

    # Regime vertical dashed separators
    for vx in [169.25, 308.25]:
        lines.append(f'  <line x1="{vx:.2f}" y1="26.5" x2="{vx:.2f}" y2="{y0_a:.1f}" stroke="#94A3B8" stroke-width="0.55" stroke-dasharray="2.5,2"/>')

    # Understated italic regime headers (no boxes/pills)
    lines.append('  <text x="99.75" y="32.5" text-anchor="middle" font-size="7.4" font-style="italic" fill="#334155">Regime I (≤2B): Dual-Seat Synergy</text>')
    lines.append('  <text x="238.75" y="32.5" text-anchor="middle" font-size="7.4" font-style="italic" fill="#334155">Regime II (4B–9B): Nomination-Led</text>')
    lines.append('  <text x="377.75" y="32.5" text-anchor="middle" font-size="7.4" font-style="italic" fill="#334155">Regime III (35B / 27B): Convergence</text>')

    # Bars & smart staggered labels
    for g_idx, (t_key, t_lbl) in enumerate(TIERS):
        cx = group_cx[g_idx]
        vals = [cohorts[t_key][a]["itt_pass_pct"] for a in ARMS]
        y_tops = []
        for i, val in enumerate(vals):
            bx = cx + bar_offs[i]
            bh = val * sc_a
            by = y0_a - bh
            y_tops.append(by)
            fill, stroke, _ = arm_styles[i]
            lines.append(f'  <rect x="{bx:.2f}" y="{by:.2f}" width="{bar_w:.2f}" height="{bh:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="0.4"/>')

        lbl_ys = [yt - 2.2 for yt in y_tops]
        stag = [False] * 5
        for i in range(1, 5):
            if abs(lbl_ys[i] - lbl_ys[i - 1]) < 5.8:
                if y_tops[i] <= y_tops[i - 1]:
                    lbl_ys[i] = min(lbl_ys[i], lbl_ys[i - 1] - 6.3)
                    stag[i] = True
                else:
                    cand = lbl_ys[i] - 6.3
                    if i >= 2 and abs(cand - lbl_ys[i - 2]) < 5.6:
                        lbl_ys[i] = lbl_ys[i - 1] - 6.3
                        stag[i] = True
                    else:
                        lbl_ys[i - 1] = min(lbl_ys[i - 1], cand)
                        stag[i - 1] = True

        for i, val in enumerate(vals):
            bx_c = cx + bar_offs[i] + bar_w / 2.0
            if stag[i] and (y_tops[i] - lbl_ys[i]) > 5.5:
                lines.append(f'  <line x1="{bx_c:.2f}" y1="{lbl_ys[i]+1.2:.2f}" x2="{bx_c:.2f}" y2="{y_tops[i]-0.6:.2f}" stroke="#64748B" stroke-width="0.4"/>')
            fw = ' font-weight="700"' if i == 4 else ""
            col = "#111827" if i == 4 else "#374151"
            lines.append(f'  <text x="{bx_c:.2f}" y="{lbl_ys[i]:.2f}" text-anchor="middle" font-size="6.2"{fw} fill="{col}">{val:.1f}</text>')

        lines.append(f'  <text x="{cx:.2f}" y="110.0" text-anchor="middle" font-size="8.0" font-weight="700" fill="#111827">{t_lbl}</text>')

    # Panel (a) crisp L-shaped black axes
    lines.append(f'  <line x1="28" y1="26.5" x2="28" y2="{y0_a:.1f}" stroke="#111827" stroke-width="0.7"/>')
    lines.append(f'  <line x1="28" y1="{y0_a:.1f}" x2="448" y2="{y0_a:.1f}" stroke="#111827" stroke-width="0.7"/>')

    # ---------------- PANEL (b) ----------------
    lines.append('  <text x="28" y="125.5" font-size="8.8" font-weight="700" fill="#111827">(b) Path-B marginal seat upgrades and super-additive interaction (pp)</text>')

    # Compact legend below (b) title
    lines.append('  <rect x="36" y="131.0" width="7.5" height="6.0" fill="#2B5B9E" stroke="#0F172A" stroke-width="0.45"/>')
    lines.append('  <text x="46" y="136.5" font-size="7.5" fill="#1F2937">Hop 1: Upgrade Nomination [(J, S) − (S, S)]</text>')
    lines.append('  <rect x="218" y="131.0" width="7.5" height="6.0" fill="#2A7F62" stroke="#0F3D2E" stroke-width="0.45"/>')
    lines.append('  <text x="228" y="136.5" font-size="7.5" fill="#1F2937">Hop 2: Upgrade Arbitration [(J, J) − (J, S)]</text>')

    y0_b = 201.0
    sc_b = 2.00  # 0..+20 -> 201..161; +20.7 -> 159.6

    for pp in [0, 5, 10, 15, 20]:
        y = y0_b - pp * sc_b
        if pp > 0:
            lines.append(f'  <line x1="28" y1="{y:.2f}" x2="448" y2="{y:.2f}" stroke="#E5E7EB" stroke-width="0.45"/>')
        lines.append(f'  <line x1="25.5" y1="{y:.2f}" x2="28" y2="{y:.2f}" stroke="#111827" stroke-width="0.65"/>')
        lbl = f"+{pp}" if pp > 0 else "0"
        lines.append(f'  <text x="23.5" y="{y+2.5:.2f}" text-anchor="end" font-size="7.5" fill="#1F2937">{lbl}</text>')

    for vx in [169.25, 308.25]:
        lines.append(f'  <line x1="{vx:.2f}" y1="142.0" x2="{vx:.2f}" y2="{y0_b:.1f}" stroke="#94A3B8" stroke-width="0.55" stroke-dasharray="2.5,2"/>')

    hop1_c = contrasts["pathB_e1_jev_given_self_mt"]["bfcl_600"]
    hop2_c = contrasts["pathB_mt_jev_given_jev_e1"]["bfcl_600"]

    for g_idx, (t_key, t_lbl) in enumerate(TIERS):
        cx = group_cx[g_idx]
        h1_pp = hop1_c["by_tier"][t_key]["net_pp"]
        h1_p = hop1_c["holm_m6"]["task_cluster_sign_flip_p"][t_key]
        h2_pp = hop2_c["by_tier"][t_key]["net_pp"]
        h2_p = hop2_c["holm_m6"]["task_cluster_sign_flip_p"][t_key]
        d_pp = inter["by_tier"][t_key]["net_interaction_pp"]
        d_p = inter["holm_m6"]["task_cluster_sign_flip_p"][t_key]

        n0_n = cohorts[t_key]["N0"]["n_pass"]
        js_n = cohorts[t_key]["JevExam1-SelfMT-NoSandbox"]["n_pass"]
        sj_n = cohorts[t_key]["SelfExam1-JevMT-NoSandbox"]["n_pass"]
        jj_n = cohorts[t_key]["JevExam1-JevMT-NoSandbox"]["n_pass"]
        js_lift = round((js_n - n0_n) / (jj_n - n0_n) * 100)
        sj_lift = round((sj_n - n0_n) / (jj_n - n0_n) * 100)

        h1_px = max(1.2, h1_pp * sc_b)
        h2_px = max(1.2, h2_pp * sc_b)
        y1 = y0_b - h1_px
        y2 = y0_b - h2_px
        s1 = "*" if h1_p < 0.05 else ""
        s2 = "*" if h2_p < 0.05 else ""
        sd = "*" if d_p < 0.05 else ""

        lines.append(f'  <rect x="{cx-17.5:.2f}" y="{y1:.2f}" width="16.0" height="{h1_px:.2f}" fill="#2B5B9E" stroke="#0F172A" stroke-width="0.4"/>')
        lines.append(f'  <text x="{cx-9.5:.2f}" y="{y1-2.5:.2f}" text-anchor="middle" font-size="7.1" font-weight="700" fill="#1E3A8A">+{h1_pp:.1f}{s1}</text>')

        lines.append(f'  <rect x="{cx+1.5:.2f}" y="{y2:.2f}" width="16.0" height="{h2_px:.2f}" fill="#2A7F62" stroke="#0F3D2E" stroke-width="0.4"/>')
        lines.append(f'  <text x="{cx+9.5:.2f}" y="{y2-2.5:.2f}" text-anchor="middle" font-size="7.1" font-weight="700" fill="#1E5E49">+{h2_pp:.1f}{s2}</text>')

        if t_key in ("qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-9b"):
            ann = f'<tspan font-style="italic">Δ</tspan><tspan font-size="5.3" dy="1.4">inter</tspan><tspan dy="-1.4"> = +{d_pp:.1f}{sd} pp</tspan>'
        elif t_key in ("qwen3.5-4b", "qwen3.5-35b-a3b-awq"):
            ann = f'1-seat [J,S]: {js_lift}% lift'
        else:
            ann = f'1-seat [S,J]: {sj_lift}% lift'
        lines.append(f'  <text x="{cx:.2f}" y="148.5" text-anchor="middle" font-size="7.2" font-style="italic" fill="#1F2937">{ann}</text>')
        lines.append(f'  <text x="{cx:.2f}" y="211.0" text-anchor="middle" font-size="8.0" font-weight="700" fill="#111827">{t_lbl}</text>')

    lines.append(f'  <line x1="28" y1="142.0" x2="28" y2="{y0_b:.1f}" stroke="#111827" stroke-width="0.7"/>')
    lines.append(f'  <line x1="28" y1="{y0_b:.1f}" x2="448" y2="{y0_b:.1f}" stroke="#111827" stroke-width="0.7"/>')
    lines.append('</svg>')
    return "\n".join(lines), W, H


def compile_swift_tool():
    swift_src = TMP / "svg_to_pdf.swift"
    subprocess.run(
        ["mac", "sh", "-c", f'swiftc -O "{swift_src}" -o "{SVG_TO_PDF}"'],
        check=True,
    )
    print(f"[SWIFT OK] Compiled {SVG_TO_PDF}")


def export_vector_pdf(name: str, svg_str: str, w: int, h: int):
    svg_p = TMP / f"{name}.svg"
    html_p = TMP / f"{name}.html"
    pdf_p = LB / f"{name}.pdf"
    svg_p.write_text(svg_str, encoding="utf-8")
    html_p.write_text(wrap_inline_svg_html(svg_str, w, h), encoding="utf-8")
    subprocess.run(["mac", str(SVG_TO_PDF), str(html_p), str(w), str(h), str(pdf_p)], check=True)
    # Render standalone PNG preview for inspection
    subprocess.run(["mac", str(TMP / "pdf_to_pngs"), str(pdf_p), str(TMP / f"preview_{name}_p")], check=True)


def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    f1_svg, w1, h1 = build_fig1_svg()
    f2_svg, w2, h2 = build_fig2_svg(data)
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / "fig1_protocol.svg").write_text(f1_svg, encoding="utf-8")
    (TMP / "fig2_regimes.svg").write_text(f2_svg, encoding="utf-8")
    if shutil.which("mac") is not None:
        compile_swift_tool()
        export_vector_pdf("fig1_protocol", f1_svg, w1, h1)
        export_vector_pdf("fig2_regimes", f2_svg, w2, h2)
    else:
        print(f"Wrote vector SVGs to {TMP} (prebuilt PDFs are bundled in figures/)")


if __name__ == "__main__":
    main()
