"""
Interactive Altair chart builders for the ResearchLens dashboard.

Pure Altair + pandas module (no heavy ML imports) so Streamlit starts instantly.
"""

import re
import altair as alt
import pandas as pd

# Cohesive scientific palette
PALETTE = {
    "indigo": "#4F46E5",
    "violet": "#7C3AED",
    "sky": "#0EA5E9",
    "teal": "#0D9488",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "orange": "#F97316",
    "rose": "#EF4444",
    "slate": "#64748B",
}

ROLE_COLORS = {
    "headline": "#4F46E5",
    "comparator": "#F59E0B",
    "external_test": "#0D9488",
    "training": "#0EA5E9",
    "subgroup": "#7C3AED",
    "difference": "#10B981",
    "range": "#94A3B8",
}

COMPARABILITY_COLORS = {
    "directly_comparable": "#10B981",
    "partially_comparable": "#F59E0B",
    "not_directly_comparable": "#EF4444",
    "insufficient_evidence": "#94A3B8",
}

STRENGTH_COLORS = {
    "strong": "#10B981",
    "moderate": "#0EA5E9",
    "interpretive": "#F59E0B",
    "unverified": "#EF4444",
}

ENTITY_COLORS = {
    "patients": "#4F46E5",
    "examinations": "#0D9488",
    "mammograms": "#F59E0B",
    "images": "#7C3AED",
    "unknown": "#94A3B8",
}


def _short_label(source_file: str, paper_aliases: dict = None, max_len: int = 24) -> str:
    alias = (paper_aliases or {}).get(source_file, "")
    stem = source_file.replace(".pdf", "").replace("_", " ").replace("-", " ").strip()
    if len(stem) > max_len:
        stem = stem[: max_len - 1].rstrip() + "…"
    return f"{alias} · {stem}" if alias else stem


def _parse_ci_bounds(ci_text):
    """Extract numeric (low, high) CI bounds if present (ignores s.d. strings)."""
    if not ci_text or "s.d" in ci_text.lower() or "sd" in ci_text.lower():
        return None, None
    m = re.search(r"(\d+\.\d+)\s*(?:to|[-–—,])\s*(\d+\.\d+)", ci_text)
    if not m:
        return None, None
    lo, hi = float(m.group(1)), float(m.group(2))
    if 0.0 <= lo <= hi <= 1.0:
        return lo, hi
    return None, None


def _style_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.properties(autosize=alt.AutoSizeParams(type="fit", contains="padding"))
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            labelColor="#334155",
            titleColor="#0F172A",
            gridColor="#E2E8F0",
            domainColor="#CBD5E1",
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight="bold",
        )
        .configure_legend(
            labelColor="#334155",
            titleColor="#0F172A",
            orient="top",
            symbolSize=120,
        )
        .configure_title(
            color="#0F172A",
            fontSize=15,
            fontWeight="bold",
            anchor="start",
        )
    )


def _classify_who(subject: str, role: str) -> str:
    """Map metric subject/role into a plain-English group for easy visual reading."""
    s = (subject or "").lower()
    r = (role or "").lower()
    if "with ai" in s or "assisted" in s or "ai-assisted" in s or "ai +" in s:
        return "AI + Radiologists"
    if r == "comparator" or any(k in s for k in ("radiologist", "human", "reader", "doctor")):
        return "Radiologists Alone"
    return "AI Alone"


def _short_cohort_label(cohort: str) -> str:
    if not cohort:
        return ""
    low = cohort.lower()
    if low in ("overall", "none"):
        return ""
    if "uk" in low and "screen" in low:
        return "UK screening"
    if "us" in low and "screen" in low:
        return "US screening"
    if "us" in low and "dataset" in low:
        return "US reader study"
    if "bcdr" in low or "external" in low:
        return "External test (BCDR)"
    if "realistic" in low or "screening" in low:
        return "Screening cohort"
    if "symmetric" in low:
        return "Symmetric cohort"
    return cohort if len(cohort) <= 22 else cohort[:21].rstrip() + "…"


def make_head_to_head_chart(profiles, paper_aliases=None):
    """
    Paired dumbbell chart showing ONLY within-study head-to-head comparisons
    where the SAME paper tested both AI (or AI-assisted doctors) and human
    doctors alone on the same cases.
    Returns (chart, summary_lines).
    """
    pairs = []
    for p in profiles:
        alias = (paper_aliases or {}).get(p.source_file, _short_label(p.source_file, None, 14))
        yr = f" ({p.year.value})" if p.year.value else ""
        # Group AUC headline/comparator entries by normalized cohort key
        by_cohort = {}
        for m in p.headline_results:
            if "auc" not in (m.metric_name or "").lower():
                continue
            role = (m.role or "").lower()
            if role not in ("headline", "comparator"):
                continue
            try:
                val = float(str(m.value).strip().rstrip("%"))
            except ValueError:
                continue
            if not (0.45 <= val <= 1.0):
                continue
            ckey = (m.cohort or "overall").strip().lower()
            if ckey in ("none", ""):
                ckey = "overall"
            by_cohort.setdefault(ckey, []).append((m, val))

        for ckey, items in by_cohort.items():
            ai_items = [(m, v) for m, v in items if _classify_who(m.subject, m.role) != "Radiologists Alone"]
            doc_items = [(m, v) for m, v in items if _classify_who(m.subject, m.role) == "Radiologists Alone"]
            if not ai_items or not doc_items:
                continue
            ai_m, ai_val = ai_items[0]
            doc_m, doc_val = doc_items[0]
            ai_who = _classify_who(ai_m.subject, ai_m.role)
            cohort_txt = _short_cohort_label(ai_m.cohort or doc_m.cohort)
            row_label = f"{alias}{yr} · {cohort_txt}" if cohort_txt else f"{alias}{yr}"
            diff = ai_val - doc_val
            sign = "+" if diff >= 0 else ""
            pairs.append({
                "Study": row_label,
                "Human": doc_val,
                "AI": ai_val,
                "Diff": diff,
                "Diff Label": f"{sign}{diff:.3f}",
                "AI Type": ai_who,
                "Human Subject": doc_m.subject,
                "AI Subject": ai_m.subject,
                "Human CI": doc_m.ci or "Not reported",
                "AI CI": ai_m.ci or "Not reported",
            })

    if not pairs:
        return None, []

    df_pairs = pd.DataFrame(pairs)
    order = df_pairs.sort_values("Diff", ascending=False)["Study"].tolist()
    lo = max(0.50, min(df_pairs["Human"].min(), df_pairs["AI"].min()) - 0.05)
    hi = min(1.00, max(df_pairs["Human"].max(), df_pairs["AI"].max()) + 0.08)

    # Melt into dot rows for crisp legend + hover tooltips
    dot_rows = []
    for row in pairs:
        dot_rows.append({
            "Study": row["Study"],
            "Group": "Radiologists Alone",
            "AUC": row["Human"],
            "Label": f"{row['Human']:.3f}",
            "Detail": row["Human Subject"],
            "CI": row["Human CI"],
        })
        dot_rows.append({
            "Study": row["Study"],
            "Group": row["AI Type"],
            "AUC": row["AI"],
            "Label": f"{row['AI']:.3f}",
            "Detail": row["AI Subject"],
            "CI": row["AI CI"],
        })
    df_dots = pd.DataFrame(dot_rows)

    connectors = (
        alt.Chart(df_pairs)
        .mark_rule(strokeWidth=5, color="#CBD5E1", strokeCap="round")
        .encode(
            y=alt.Y("Study:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
            x=alt.X("Human:Q", scale=alt.Scale(domain=[lo, hi]), title="AUC Score (same cases tested by both)"),
            x2="AI:Q",
            tooltip=["Study:N", "Human:Q", "AI:Q", "Diff Label:N"],
        )
    )

    present_groups = [g for g in ["Radiologists Alone", "AI + Radiologists", "AI Alone"] if g in df_dots["Group"].values]
    color_map = {"Radiologists Alone": "#F59E0B", "AI + Radiologists": "#0D9488", "AI Alone": "#4F46E5"}

    dots = (
        alt.Chart(df_dots)
        .mark_circle(size=280, opacity=1.0, stroke="#FFFFFF", strokeWidth=2)
        .encode(
            y=alt.Y("Study:N", sort=order),
            x=alt.X("AUC:Q", scale=alt.Scale(domain=[lo, hi])),
            color=alt.Color(
                "Group:N",
                sort=present_groups,
                scale=alt.Scale(domain=present_groups, range=[color_map[g] for g in present_groups]),
                title="Who Was Tested",
            ),
            tooltip=["Study:N", "Group:N", "Detail:N", "Label:N", "CI:N"],
        )
    )

    doc_labels = (
        alt.Chart(df_pairs)
        .mark_text(align="right", dx=-12, fontSize=12, fontWeight="bold", color="#B45309")
        .encode(
            y=alt.Y("Study:N", sort=order),
            x=alt.X("Human:Q", scale=alt.Scale(domain=[lo, hi])),
            text=alt.Text("Human:Q", format=".3f"),
        )
    )
    ai_labels = (
        alt.Chart(df_pairs)
        .mark_text(align="left", dx=12, fontSize=12, fontWeight="bold", color="#312E81")
        .encode(
            y=alt.Y("Study:N", sort=order),
            x=alt.X("AI:Q", scale=alt.Scale(domain=[lo, hi])),
            text=alt.Text("AI:Q", format=".3f"),
        )
    )
    diff_badges = (
        alt.Chart(df_pairs)
        .mark_text(dy=-16, fontSize=11, fontWeight="bold", color="#059669")
        .encode(
            y=alt.Y("Study:N", sort=order),
            x=alt.X("mid:Q", scale=alt.Scale(domain=[lo, hi])),
            text="Diff Label:N",
        )
        .transform_calculate(mid="(datum.Human + datum.AI) / 2")
    )

    chart = (connectors + dots + doc_labels + ai_labels + diff_badges).properties(
        title=alt.TitleParams(
            text="Did AI Beat or Help Doctors? (Same-Study Head-to-Head)",
            subtitle="Orange = doctors alone · Indigo/Teal = AI or AI-assisted doctors · Green label = AUC gain on identical cases",
            subtitleColor="#64748B",
            subtitleFontSize=12,
        ),
        height=max(210, len(pairs) * 68 + 65),
    )

    summaries = [
        f"<strong>{p['Study']}</strong>: {p['AI Type']} scored <strong>{p['AI']:.3f}</strong> vs. doctors <strong>{p['Human']:.3f}</strong> (<strong>{p['Diff Label']}</strong>)"
        for p in sorted(pairs, key=lambda x: x["Diff"], reverse=True)
    ]
    return _style_chart(chart), summaries


def make_simple_auc_bars(profiles, paper_aliases=None):
    """
    Stand-alone test AUC bar chart with honest 0-to-1 baseline (bars NEVER clip!).
    Color-coded by evaluation context so users see internal vs external vs reader sets.
    """
    rows = []
    for p in profiles:
        alias = (paper_aliases or {}).get(p.source_file, _short_label(p.source_file, None, 14))
        yr = f" ({p.year.value})" if p.year.value else ""
        for m in p.headline_results:
            if "auc" not in (m.metric_name or "").lower():
                continue
            role = (m.role or "").lower()
            if role in ("training", "difference", "range", "comparator"):
                continue
            if _classify_who(m.subject, m.role) == "Radiologists Alone":
                continue
            try:
                val = float(str(m.value).strip().rstrip("%"))
            except ValueError:
                continue
            if not (0.45 <= val <= 1.0):
                continue

            cohort_txt = _short_cohort_label(m.cohort)
            if role == "external_test":
                ctx = "External test set"
            elif _classify_who(m.subject, m.role) == "AI + Radiologists":
                ctx = "AI-assisted doctors"
            elif "reader" in (m.cohort or "").lower() or "us dataset" in (m.cohort or "").lower():
                ctx = "Enriched reader study"
            else:
                ctx = "Stand-alone AI (screening/eval)"
            row_lbl = f"{alias}{yr} · {cohort_txt}" if cohort_txt else f"{alias}{yr}"

            rows.append({
                "Row": row_lbl,
                "Context": ctx,
                "AUC": val,
                "Value Label": f"{val:.3f}",
                "Subject": m.subject,
                "CI": m.ci or "Not reported",
                "Paper": p.source_file,
            })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    row_order = df.sort_values("AUC", ascending=False)["Row"].tolist()
    ctx_domain = [
        "Stand-alone AI (screening/eval)",
        "External test set",
        "AI-assisted doctors",
        "Enriched reader study",
    ]
    ctx_colors = ["#4F46E5", "#0D9488", "#0EA5E9", "#7C3AED"]
    present_ctx = [c for c in ctx_domain if c in df["Context"].values]
    present_colors = [ctx_colors[ctx_domain.index(c)] for c in present_ctx]

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=6, height=26)
        .encode(
            y=alt.Y("Row:N", sort=row_order, title=None, axis=alt.Axis(labelLimit=240)),
            x=alt.X(
                "AUC:Q",
                scale=alt.Scale(domain=[0, 1.08]),
                title="Test AUC Score (0 = worst, 0.5 = random guess, 1.0 = perfect)",
            ),
            color=alt.Color(
                "Context:N",
                sort=present_ctx,
                scale=alt.Scale(domain=present_ctx, range=present_colors),
                title="Test Type",
            ),
            tooltip=["Row:N", "Context:N", "Subject:N", "Value Label:N", "CI:N"],
        )
    )
    text = (
        alt.Chart(df)
        .mark_text(align="left", dx=8, fontSize=12, fontWeight="bold", color="#0F172A")
        .encode(
            y=alt.Y("Row:N", sort=row_order),
            x=alt.X("AUC:Q", scale=alt.Scale(domain=[0, 1.08])),
            text="Value Label:N",
        )
    )
    height = max(230, len(df) * 42 + 65)
    chart = (bars + text).properties(
        title=alt.TitleParams(
            text="How Well Did AI Score on Each Test Cohort?",
            subtitle="Bars start honestly at 0.0 · Lower score in an enriched set ≠ weaker model (it just means harder cases!)",
            subtitleColor="#64748B",
            subtitleFontSize=12,
        ),
        height=height,
    )
    return _style_chart(chart)


def make_clean_sample_size_bars(sample_sizes, profiles_by_file=None, paper_aliases=None):
    """Clean horizontal bar chart with exact formatted count + unit beside each bar."""
    rows = []
    for ss in sample_sizes:
        if ss.numeric_value is None:
            continue
        entity = (ss.counted_entity or "units").lower()
        alias = (paper_aliases or {}).get(ss.source_file, _short_label(ss.source_file, None, 14))
        prof = (profiles_by_file or {}).get(ss.source_file)
        yr = f" ({prof.year.value})" if prof and prof.year.value else ""
        display_label = ss.raw_value.strip() if ss.raw_value else f"{int(ss.numeric_value):,} {entity}"
        rows.append({
            "Paper": f"{alias}{yr}",
            "Count": int(ss.numeric_value),
            "Entity": entity.capitalize(),
            "Label": display_label,
            "File": ss.source_file,
        })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    entities = sorted(df["Entity"].unique())
    color_lookup = {
        "Patients": "#4F46E5",
        "Examinations": "#0D9488",
        "Mammograms": "#F59E0B",
        "Images": "#7C3AED",
    }
    x_max = int(df["Count"].max() * 1.38)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=6, height=30)
        .encode(
            y=alt.Y("Paper:N", sort="-x", title=None),
            x=alt.X("Count:Q", scale=alt.Scale(domain=[0, x_max]), title="Reported Count"),
            color=alt.Color(
                "Entity:N",
                scale=alt.Scale(
                    domain=entities,
                    range=[color_lookup.get(e, "#64748B") for e in entities],
                ),
                title="Unit Counted",
            ),
            tooltip=["File:N", "Label:N", "Entity:N"],
        )
    )
    text = (
        alt.Chart(df)
        .mark_text(align="left", dx=8, fontSize=12, fontWeight="bold", color="#0F172A")
        .encode(
            y=alt.Y("Paper:N", sort="-x"),
            x=alt.X("Count:Q", scale=alt.Scale(domain=[0, x_max])),
            text="Label:N",
        )
    )
    chart = (bars + text).properties(
        title=alt.TitleParams(
            text="Study Sizes — Watch the Units!",
            subtitle="Patients ≠ examinations ≠ mammograms",
            subtitleColor="#64748B",
            subtitleFontSize=12,
        ),
        height=max(210, len(df) * 52 + 60),
    )
    return _style_chart(chart)


def make_auc_comparison_chart(profiles, paper_aliases=None):
    """
    Interactive dot + 95% CI forest plot comparing reported AUC values
    across selected papers, color-coded by metric role.
    """
    rows = []
    for p in profiles:
        p_label = (paper_aliases or {}).get(p.source_file, p.source_file[:14])
        for m in p.headline_results:
            if "auc" not in (m.metric_name or "").lower() or "diff" in (m.role or "").lower():
                continue
            try:
                val = float(str(m.value).strip().rstrip("%"))
            except ValueError:
                continue
            if not (0.4 <= val <= 1.0):
                continue
            lo, hi = _parse_ci_bounds(m.ci)
            cohort = f" ({m.cohort})" if m.cohort and m.cohort.lower() != "overall" else ""
            row_label = f"{p_label} · {m.subject}{cohort}"
            if len(row_label) > 50:
                row_label = row_label[:49] + "…"
            rows.append({
                "Label": row_label,
                "Paper": p.source_file,
                "Alias": p_label,
                "Role": m.role,
                "Subject": m.subject,
                "Cohort": m.cohort or "overall",
                "AUC": val,
                "CI Low": lo if lo is not None else val,
                "CI High": hi if hi is not None else val,
                "Has CI": lo is not None,
                "CI Text": m.ci or "Not reported",
                "Strength": m.evidence_strength,
            })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    domain_lo = max(0.45, min(df["CI Low"].min(), df["AUC"].min()) - 0.04)
    domain_hi = min(1.0, max(df["CI High"].max(), df["AUC"].max()) + 0.03)
    roles_present = sorted(df["Role"].unique())

    base = alt.Chart(df).encode(
        y=alt.Y("Label:N", sort=alt.EncodingSortField(field="AUC", order="descending"), title=None),
        color=alt.Color(
            "Role:N",
            scale=alt.Scale(
                domain=roles_present,
                range=[ROLE_COLORS.get(r, "#64748B") for r in roles_present],
            ),
            title="Metric Role",
        ),
    )

    ci_df = df[df["Has CI"]]
    layers = []
    if not ci_df.empty:
        whiskers = (
            alt.Chart(ci_df)
            .mark_rule(strokeWidth=3, opacity=0.65, strokeCap="round")
            .encode(
                y=alt.Y("Label:N", sort=alt.EncodingSortField(field="AUC", order="descending")),
                x=alt.X("CI Low:Q", scale=alt.Scale(domain=[domain_lo, domain_hi]), title="AUC Score"),
                x2="CI High:Q",
                color=alt.Color(
                    "Role:N",
                    scale=alt.Scale(
                        domain=roles_present,
                        range=[ROLE_COLORS.get(r, "#64748B") for r in roles_present],
                    ),
                ),
                tooltip=["Alias:N", "Subject:N", "Cohort:N", "Role:N", "AUC:Q", "CI Text:N", "Strength:N"],
            )
        )
        layers.append(whiskers)

    points = base.mark_circle(size=180, opacity=1.0, stroke="#FFFFFF", strokeWidth=1.5).encode(
        x=alt.X("AUC:Q", scale=alt.Scale(domain=[domain_lo, domain_hi]), title="AUC Score (with 95% CI where reported)"),
        tooltip=["Alias:N", "Paper:N", "Subject:N", "Cohort:N", "Role:N", "AUC:Q", "CI Text:N", "Strength:N"],
    )
    labels = base.mark_text(align="left", dx=10, fontSize=11, fontWeight="bold").encode(
        x=alt.X("CI High:Q", scale=alt.Scale(domain=[domain_lo, domain_hi])),
        text=alt.Text("AUC:Q", format=".3f"),
    )
    layers.extend([points, labels])

    height = max(220, len(df) * 34 + 50)
    chart = alt.layer(*layers).properties(
        title="AUC Performance Comparison (Forest Plot)",
        height=height,
    )
    return _style_chart(chart)


def make_sample_size_chart(sample_sizes, paper_aliases=None):
    """Horizontal bar chart color-coded by counted entity (patients vs exams vs mammograms)."""
    rows = []
    for ss in sample_sizes:
        if ss.numeric_value is None:
            continue
        entity = (ss.counted_entity or "unknown").lower()
        rows.append({
            "Paper": _short_label(ss.source_file, paper_aliases, max_len=26),
            "Full File": ss.source_file,
            "Count": int(ss.numeric_value),
            "Entity": entity,
            "Raw": ss.raw_value or str(ss.numeric_value),
            "Conflict": "Yes" if ss.entity_conflict else "No",
        })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    entities = sorted(df["Entity"].unique())
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=6, height=28)
        .encode(
            y=alt.Y("Paper:N", sort="-x", title=None),
            x=alt.X("Count:Q", title="Reported Sample Size (do NOT sum different units)"),
            color=alt.Color(
                "Entity:N",
                scale=alt.Scale(
                    domain=entities,
                    range=[ENTITY_COLORS.get(e, "#64748B") for e in entities],
                ),
                title="Counted Entity",
            ),
            tooltip=["Full File:N", "Raw:N", "Entity:N", "Conflict:N"],
        )
    )
    text = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, fontSize=11, fontWeight="bold", color="#0F172A")
        .encode(
            y=alt.Y("Paper:N", sort="-x"),
            x=alt.X("Count:Q"),
            text=alt.Text("Count:Q", format=","),
        )
    )
    chart = (bars + text).properties(
        title="Sample Sizes by Counted Entity",
        height=max(200, len(df) * 44 + 40),
    )
    return _style_chart(chart)


def make_comparability_donut(report):
    """Donut chart showing distribution of formal comparability states."""
    counts = {
        "directly_comparable": 0,
        "partially_comparable": 0,
        "not_directly_comparable": 0,
        "insufficient_evidence": 0,
    }
    counts[report.sample_size_comparison.comparability] = (
        counts.get(report.sample_size_comparison.comparability, 0) + 1
    )
    for row in report.study_characteristics:
        counts[row.comparability] = counts.get(row.comparability, 0) + 1
    for mc in report.metric_comparisons:
        counts[mc.comparability] = counts.get(mc.comparability, 0) + 1

    label_map = {
        "directly_comparable": "Directly comparable",
        "partially_comparable": "Partially comparable",
        "not_directly_comparable": "Not directly comparable",
        "insufficient_evidence": "Insufficient evidence",
    }
    rows = [
        {"Status": label_map[k], "Key": k, "Count": v}
        for k, v in counts.items()
        if v > 0
    ]
    if not rows:
        return None

    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_arc(innerRadius=54, outerRadius=95, stroke="#FFFFFF", strokeWidth=2)
        .encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=[r["Status"] for r in rows],
                    range=[COMPARABILITY_COLORS[r["Key"]] for r in rows],
                ),
                title="Comparability",
            ),
            tooltip=["Status:N", "Count:Q"],
        )
        .properties(title="Comparability Breakdown", height=250)
    )
    return _style_chart(chart)


def make_profile_quality_chart(profiles, paper_aliases=None):
    """Grouped bar chart of Field Coverage, Evidence Coverage, and Quote Accuracy."""
    rows = []
    for p in profiles:
        label = (paper_aliases or {}).get(p.source_file, _short_label(p.source_file, None, 18))
        rows.extend([
            {"Paper": label, "Metric": "Field Coverage", "Score": round(p.field_coverage * 100, 1)},
            {"Paper": label, "Metric": "Evidence Coverage", "Score": round(p.evidence_coverage * 100, 1)},
            {"Paper": label, "Metric": "Quote Accuracy", "Score": round(p.extraction_accuracy * 100, 1)},
        ])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Paper:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Metric:N",
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 105]), title="Percentage (%)"),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=["Field Coverage", "Evidence Coverage", "Quote Accuracy"],
                    range=["#4F46E5", "#0EA5E9", "#10B981"],
                ),
                title=None,
            ),
            tooltip=["Paper:N", "Metric:N", "Score:Q"],
        )
        .properties(title="Profile Quality Measures (%)", height=260)
    )
    return _style_chart(chart)


def make_evidence_strength_chart(profiles, paper_aliases=None):
    """Stacked bar chart of strong / moderate / interpretive / unverified evidence items."""
    order = ["strong", "moderate", "interpretive", "unverified"]
    rows = []
    for p in profiles:
        label = (paper_aliases or {}).get(p.source_file, _short_label(p.source_file, None, 18))
        sc = p.strength_counts or {}
        for level in order:
            rows.append({
                "Paper": label,
                "Strength": level,
                "Count": int(sc.get(level, 0)),
            })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("Paper:N", title=None),
            x=alt.X("Count:Q", title="Number of Extracted Items"),
            color=alt.Color(
                "Strength:N",
                scale=alt.Scale(
                    domain=order,
                    range=[STRENGTH_COLORS[s] for s in order],
                ),
                title="Evidence Strength",
            ),
            order=alt.Order("Strength:N"),
            tooltip=["Paper:N", "Strength:N", "Count:Q"],
        )
        .properties(title="Evidence Strength Distribution", height=260)
    )
    return _style_chart(chart)


def make_gap_breakdown_chart(gap_report):
    """Bar chart summarizing scientific gaps vs separated data-quality issues."""
    df = pd.DataFrame([
        {"Category": "Observed Gaps", "Count": gap_report.observed_count, "Color": "#EF4444"},
        {"Category": "Potential Gaps", "Count": gap_report.potential_count, "Color": "#F59E0B"},
        {"Category": "Hypotheses", "Count": gap_report.hypothesis_count, "Color": "#7C3AED"},
        {"Category": "Data-Quality Issues", "Count": gap_report.data_quality_count, "Color": "#64748B"},
    ])
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, width=48)
        .encode(
            x=alt.X("Category:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Count:Q", title="Findings Count", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(
                    domain=df["Category"].tolist(),
                    range=df["Color"].tolist(),
                ),
                legend=None,
            ),
            tooltip=["Category:N", "Count:Q"],
        )
    )
    text = (
        alt.Chart(df)
        .mark_text(dy=-8, fontSize=13, fontWeight="bold", color="#0F172A")
        .encode(x=alt.X("Category:N", sort=None), y="Count:Q", text="Count:Q")
    )
    return _style_chart((bars + text).properties(title="Research Gaps & QA Breakdown", height=250))


def make_corpus_composition_chart(library, paper_aliases=None):
    """Stacked horizontal bar chart of text chunks vs table chunks per paper."""
    rows = []
    for p in library:
        label = _short_label(p["source_file"], paper_aliases, max_len=28)
        rows.append({"Paper": label, "Type": "Text chunks", "Chunks": int(p["text_chunks"])})
        rows.append({"Paper": label, "Type": "Table rows", "Chunks": int(p["table_chunks"])})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4, height=24)
        .encode(
            y=alt.Y("Paper:N", title=None),
            x=alt.X("Chunks:Q", title="Indexed Chunks"),
            color=alt.Color(
                "Type:N",
                scale=alt.Scale(
                    domain=["Text chunks", "Table rows"],
                    range=["#4F46E5", "#14B8A6"],
                ),
                title="Chunk Type",
            ),
            tooltip=["Paper:N", "Type:N", "Chunks:Q"],
        )
        .properties(title="Corpus Composition by Paper", height=max(200, len(library) * 42 + 40))
    )
    return _style_chart(chart)


def make_chunk_length_histogram(chunks):
    """Distribution histogram of character lengths across indexed chunks."""
    if not chunks:
        return None
    df = pd.DataFrame([
        {
            "Chars": len(c["content"]),
            "Type": "Table row" if c.get("metadata", {}).get("content_type") == "table_row" else "Text",
        }
        for c in chunks
    ])
    chart = (
        alt.Chart(df)
        .mark_bar(opacity=0.85, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Chars:Q", bin=alt.Bin(maxbins=24), title="Chunk Length (characters)"),
            y=alt.Y("count()", title="Chunks"),
            color=alt.Color(
                "Type:N",
                scale=alt.Scale(domain=["Text", "Table row"], range=["#6366F1", "#14B8A6"]),
                title="Chunk Type",
            ),
            tooltip=["Type:N", "count()"],
        )
        .properties(title="Chunk Length Distribution", height=240)
    )
    return _style_chart(chart)


def make_eval_query_chart(eval_report):
    """Grouped bar chart of per-query retrieval metrics from latest_eval_report.json."""
    details = (eval_report or {}).get("retrieval_quality", {}).get("details", [])
    if not details:
        return None
    rows = []
    for d in details:
        short_id = d["id"].replace("ret_", "")
        rows.extend([
            {"Query": short_id, "Metric": "Recall@5", "Score": d.get("recall@5", 0.0)},
            {"Query": short_id, "Metric": "Recall@10", "Score": d.get("recall@10", 0.0)},
            {"Query": short_id, "Metric": "NormP@5", "Score": d.get("norm_precision@5", d.get("precision@5", 0.0))},
            {"Query": short_id, "Metric": "MRR", "Score": d.get("mrr", 0.0)},
        ])
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Query:N", title=None, axis=alt.Axis(labelAngle=-25)),
            xOffset="Metric:N",
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.08]), title="Score (0–1)"),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=["Recall@5", "Recall@10", "NormP@5", "MRR"],
                    range=["#4F46E5", "#0EA5E9", "#10B981", "#F59E0B"],
                ),
                title=None,
            ),
            tooltip=["Query:N", "Metric:N", "Score:Q"],
        )
        .properties(title="Per-Query Retrieval Performance (Gold Benchmark)", height=310)
    )
    return _style_chart(chart)


def make_eval_dimensions_chart(eval_report):
    """Summary bar chart comparing headline scores across all 4 evaluation dimensions."""
    if not eval_report:
        return None
    r = eval_report.get("retrieval_quality", {})
    e = eval_report.get("extraction_quality", {})
    c = eval_report.get("comparison_quality", {})
    g = eval_report.get("gap_quality", {})
    rows = [
        {"Dimension": "Retrieval", "Metric": "MRR", "Score": r.get("mrr", 0.0)},
        {"Dimension": "Retrieval", "Metric": "Hit@5", "Score": r.get("hit_at_5", 0.0)},
        {"Dimension": "Retrieval", "Metric": "Recall@5", "Score": r.get("recall_at_5", 0.0)},
        {"Dimension": "Extraction", "Metric": "Numeric Acc", "Score": e.get("numeric_extraction_accuracy", 0.0)},
        {"Dimension": "Extraction", "Metric": "Evidence Attr", "Score": e.get("evidence_attribution_accuracy", 0.0)},
        {"Dimension": "Extraction", "Metric": "Unit/Entity", "Score": e.get("unit_entity_accuracy", 0.0)},
        {"Dimension": "Comparison", "Metric": "Comparability", "Score": c.get("comparability_classification_accuracy", 0.0)},
        {"Dimension": "Comparison", "Metric": "Conflict Det.", "Score": c.get("conflict_detection_accuracy", 0.0)},
        {"Dimension": "Gaps", "Metric": "Traceability", "Score": g.get("evidence_traceability", 0.0)},
        {"Dimension": "Gaps", "Metric": "Overclaim Det.", "Score": g.get("overclaim_detection_accuracy", 0.0)},
    ]
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=5, height=20)
        .encode(
            y=alt.Y("Metric:N", sort=None, title=None),
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1.08]), title="Score (0–1)"),
            color=alt.Color(
                "Dimension:N",
                scale=alt.Scale(
                    domain=["Retrieval", "Extraction", "Comparison", "Gaps"],
                    range=["#4F46E5", "#10B981", "#0EA5E9", "#7C3AED"],
                ),
                title="Dimension",
            ),
            tooltip=["Dimension:N", "Metric:N", "Score:Q"],
        )
        .properties(title="4-Dimension Evaluation Summary", height=310)
    )
    return _style_chart(chart)
