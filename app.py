"""
Fault Checker — Neuro-Symbolic AI Streamlit App (Main Page)

Workflow:
  1. Upload a TEP CSV file (or generate one on the separate TEP Simulator page)
  2. View:
     - Fault Number & Name
     - Reason (Technical xmeas/xmv + Easy English)
     - NN Accuracy %, Symbolic Accuracy %, Combined (Neuro-Symbolic) Accuracy %
     - Accuracy Comparison Graphs (line curve over rows + bar chart)
     - How the Symbolic Rules supported the prediction

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "tep_ann_model.keras"
SCALER_PATH = BASE_DIR / "tep_scaler.joblib"
STATS_PATH = BASE_DIR / "tep_normal_stats.json"

TARGET_LABELS = [0, 1, 2, 4, 6, 11]
IDX_TO_LABEL = {i: label for i, label in enumerate(TARGET_LABELS)}

FAULT_NAMES = {
    0: "Normal Operation",
    1: "A/C Feed Ratio Change",
    2: "B Composition Change",
    4: "Reactor Cooling Water Temp Step",
    6: "A Feed Loss",
    11: "Reactor Cooling Water Temp Random Variation",
}

RULE_DESCRIPTIONS = {
    0: "IF all key sensors stay within |z| < 2.5 and volatility stays low → Normal (0)",
    1: "IF xmeas_1 is HIGH AND xmv_3 is HIGH AND xmeas_4 is LOW → Fault 1",
    2: "IF xmv_6 is HIGH AND xmeas_10 is HIGH AND xmeas_34 is LOW → Fault 2",
    4: "IF xmv_10 is HIGH AND xmeas_9 is steady (not oscillating) → Fault 4",
    6: "IF xmeas_16, xmeas_7, and xmeas_13 are all VERY HIGH → Fault 6",
    11: "IF xmeas_9 OR xmv_10 is VOLATILE (rolling std > ~2x normal) → Fault 11",
}

KEY_COLS = [
    "xmeas_1", "xmeas_4", "xmeas_7", "xmeas_9", "xmeas_10",
    "xmeas_13", "xmeas_16", "xmeas_34", "xmv_3", "xmv_6", "xmv_10",
]
FEATURE_COLS = [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{i}" for i in range(1, 12)]

ALPHA = 0.65

_XMEAS_RE = re.compile(r"(?:^|[^a-z0-9])xmeas[\s_\-\(]*0*([1-9]|[1-3][0-9]|4[0-1])(?:[\)\s_\-]|$)", re.IGNORECASE)
_XMV_RE = re.compile(r"(?:^|[^a-z0-9])xmv[\s_\-\(]*0*([1-9]|1[0-2])(?:[\)\s_\-]|$)", re.IGNORECASE)
_LABEL_CANDIDATES = ("labels", "label", "faultnumber", "fault_number", "fault_id", "fault", "idv", "class", "y")


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model_and_scaler():
    import tensorflow as tf

    return joblib.load(SCALER_PATH), tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_normal_stats():
    with open(STATS_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    return pd.Series(raw["mean"]), pd.Series(raw["std"]).replace(0, 1e-6)


# ---------------------------------------------------------------------------
# CSV normalization
# ---------------------------------------------------------------------------
def normalize_tep_csv(raw_df: pd.DataFrame):
    """Return (features_df, true_labels_or_None) or (None, None) if invalid."""
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    rename_map = {}
    label_col = None
    for col in df.columns:
        low = col.lower()
        if label_col is None and low in _LABEL_CANDIDATES:
            label_col = col

        m = _XMEAS_RE.search(col)
        if m:
            name = f"xmeas_{int(m.group(1))}"
            if name in FEATURE_COLS and name not in rename_map.values():
                rename_map[col] = name
            continue

        m = _XMV_RE.search(col)
        if m:
            name = f"xmv_{int(m.group(1))}"
            if name in FEATURE_COLS and name not in rename_map.values():
                rename_map[col] = name

    norm = df.rename(columns=rename_map)
    if any(c not in norm.columns for c in FEATURE_COLS):
        skip = {c for c in (label_col, "time_hours", "time", "sample", "run_id", "Unnamed: 0") if c}
        num_cols = [
            c for c in df.columns
            if c.lower() not in {s.lower() for s in skip} and pd.api.types.is_numeric_dtype(df[c])
        ]
        if len(num_cols) < 52:
            return None, None
        norm = df.rename(columns={num_cols[i]: FEATURE_COLS[i] for i in range(52)})

    features = norm[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    valid = features.notna().all(axis=1)
    features = features[valid].reset_index(drop=True)
    if len(features) == 0:
        return None, None

    true_labels = None
    if label_col is not None:
        parsed = pd.to_numeric(df[label_col], errors="coerce")[valid].reset_index(drop=True)
        if parsed.notna().any():
            true_labels = parsed

    return features, true_labels


# ---------------------------------------------------------------------------
# Neuro-Symbolic prediction & dual-language reasons
# ---------------------------------------------------------------------------
def symbolic_scores_batch(Z: pd.DataFrame, vol9: pd.Series, vol10: pd.Series) -> np.ndarray:
    def vramp(arr, lo, hi):
        return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

    s1 = (
        0.45 * vramp(Z["xmeas_1"].values, 2.5, 6.0)
        + 0.45 * vramp(Z["xmv_3"].values, 2.5, 6.0)
        + 0.10 * vramp(-Z["xmeas_4"].values, 1.5, 4.0)
    )
    s2 = (
        0.40 * vramp(Z["xmv_6"].values, 3.0, 8.0)
        + 0.40 * vramp(Z["xmeas_10"].values, 3.0, 8.0)
        + 0.20 * vramp(-Z["xmeas_34"].values, 2.5, 7.0)
    )
    s6 = (
        0.40 * vramp(Z["xmeas_16"].values, 6.0, 15.0)
        + 0.30 * vramp(Z["xmeas_7"].values, 6.0, 15.0)
        + 0.30 * vramp(Z["xmeas_13"].values, 6.0, 15.0)
    )
    quiet_6 = 1.0 - s6
    s11 = np.maximum(vramp(vol9.values, 1.8, 3.0), vramp(vol10.values, 2.0, 3.8)) * quiet_6
    s4 = vramp(Z["xmv_10"].values, 3.0, 6.0) * quiet_6 * (1.0 - 0.85 * s11)
    s0 = np.maximum(0.0, 1.0 - np.maximum.reduce([s1, s2, s4, s6, s11]))
    return np.column_stack([s0, s1, s2, s4, s6, s11])


def get_dual_reason(label: int, z: pd.Series, vol9: float, vol10: float) -> tuple[str, str]:
    """Return (technical_xmeas_xmv_reason, easy_english_reason)."""
    if label == 0:
        tech = (
            f"All key sensors (`xmeas_1..41`, `xmv_1..11`) stayed within normal range "
            f"(e.g. `xmeas_1` z={z['xmeas_1']:+.1f}, `xmv_10` z={z['xmv_10']:+.1f}, "
            f"`xmeas_9` vol={vol9:.1f}x, `xmv_10` vol={vol10:.1f}x)."
        )
        easy = (
            "The plant is running normally. All measured temperatures, pressures, "
            "flows, and valves are steady inside their healthy range."
        )
    elif label == 1:
        tech = (
            f"`xmeas_1` HIGH (z={z['xmeas_1']:+.1f}), `xmv_3` HIGH (z={z['xmv_3']:+.1f}), "
            f"and `xmeas_4` LOW/shifted (z={z['xmeas_4']:+.1f})."
        )
        easy = (
            "The balance of incoming raw gases (A and C feed) changed. The A feed valve "
            "opened wider to compensate, while total A & C feed flow dipped."
        )
    elif label == 2:
        tech = (
            f"`xmv_6` HIGH (z={z['xmv_6']:+.1f}), `xmeas_10` HIGH (z={z['xmeas_10']:+.1f}), "
            f"and `xmeas_34` LOW (z={z['xmeas_34']:+.1f})."
        )
        easy = (
            "The composition of feed gas B changed, causing extra buildup. The purge valve "
            "opened wider to release gas, lowering the G component level in the purge stream."
        )
    elif label == 4:
        tech = (
            f"`xmv_10` HIGH (z={z['xmv_10']:+.1f}) while `xmeas_9` remained steady "
            f"(rolling std = {vol9:.1f}x normal)."
        )
        easy = (
            "The reactor cooling water suddenly got warmer (a steady step change), so the "
            "cooling water valve opened more to keep the reactor temperature steady."
        )
    elif label == 6:
        tech = (
            f"`xmeas_16` VERY HIGH (z={z['xmeas_16']:+.1f}), `xmeas_7` VERY HIGH "
            f"(z={z['xmeas_7']:+.1f}), and `xmeas_13` VERY HIGH (z={z['xmeas_13']:+.1f})."
        )
        easy = (
            "Raw gas A feed was lost or cut off. This caused a sharp pressure spike across "
            "the stripper, reactor, and product separator units."
        )
    else:  # Fault 11
        tech = (
            f"`xmeas_9` VOLATILE (rolling std = {vol9:.1f}x normal) and "
            f"`xmv_10` VOLATILE (rolling std = {vol10:.1f}x normal)."
        )
        easy = (
            "The reactor cooling water temperature is fluctuating randomly up and down, "
            "making the reactor temperature and cooling water valve swing back and forth."
        )
    return tech, easy


def run_prediction(features: pd.DataFrame, true_labels: pd.Series | None):
    scaler, model = load_model_and_scaler()
    normal_mean, normal_std = load_normal_stats()

    # Neural branch
    nn_probs = model.predict(scaler.transform(features[FEATURE_COLS]), batch_size=256, verbose=0)
    nn_pred = np.array([IDX_TO_LABEL[i] for i in nn_probs.argmax(axis=1)])
    nn_conf = nn_probs.max(axis=1)

    # Symbolic branch
    Z = (features[KEY_COLS] - normal_mean) / normal_std
    vol9 = Z["xmeas_9"].rolling(20, min_periods=2).std().fillna(0.0)
    vol10 = Z["xmv_10"].rolling(20, min_periods=2).std().fillna(0.0)
    sym_scores = symbolic_scores_batch(Z, vol9, vol10)
    sym_pred = np.array([IDX_TO_LABEL[i] for i in sym_scores.argmax(axis=1)])
    sym_conf = sym_scores.max(axis=1)
    sym_probs = sym_scores / np.maximum(sym_scores.sum(axis=1, keepdims=True), 1e-12)

    # Combine Neural + Symbolic
    combined = ALPHA * nn_probs + (1.0 - ALPHA) * sym_probs
    agree = nn_pred == sym_pred
    override = (~agree) & (sym_conf >= 0.80) & (nn_conf < 0.80)
    nn_assist = (~agree) & (~override) & (sym_conf < 0.50)
    conflict = (~agree) & (~override) & (~nn_assist)

    final_pred = nn_pred.copy()
    final_pred[override] = sym_pred[override]
    final_pred[conflict] = np.array([IDX_TO_LABEL[i] for i in combined[conflict].argmax(axis=1)])

    final_conf = np.where(
        agree,
        ALPHA * nn_conf + (1.0 - ALPHA) * sym_probs[np.arange(len(nn_pred)), sym_scores.argmax(axis=1)],
        np.where(override, sym_conf, np.where(conflict, combined.max(axis=1), nn_conf)),
    )

    # Report the dominant fault from the faulty segment (if warmup + fault are both present)
    select_mask = np.ones(len(final_pred), dtype=bool)
    if true_labels is not None and (true_labels.isin(TARGET_LABELS) & (true_labels != 0)).any():
        select_mask = (true_labels != 0).values
    elif (final_pred != 0).any() and (final_pred != 0).mean() >= 0.20:
        select_mask = final_pred != 0

    vals, cnts = np.unique(final_pred[select_mask], return_counts=True)
    pred_label = int(vals[cnts.argmax()])

    matching = np.where(select_mask & (final_pred == pred_label))[0]
    mid = int(matching[len(matching) // 2])
    tech_reason, easy_reason = get_dual_reason(pred_label, Z.iloc[mid], float(vol9.iloc[mid]), float(vol10.iloc[mid]))

    # Compute NN, Symbolic, and Combined accuracy % + curves (or confidence if no labels)
    has_accuracy = False
    nn_pct = float(nn_conf.mean() * 100.0)
    sym_pct = float(sym_conf.mean() * 100.0)
    comb_pct = float(final_conf.mean() * 100.0)
    nn_sub = "No labels in CSV (avg NN confidence)"
    sym_sub = "No labels in CSV (avg rule score)"
    comb_sub = "No labels in CSV (avg combined confidence)"
    curve_title = "Confidence / Score Over Rows (%)"
    curve_df = pd.DataFrame({
        "Neural (NN) %": nn_conf * 100.0,
        "Symbolic Rules %": sym_conf * 100.0,
        "Combined (Neuro-Symbolic) %": final_conf * 100.0,
    })

    n_rows = len(final_pred)
    fixed_by_sym = 0
    broken_by_sym = 0

    if true_labels is not None:
        known = true_labels.isin(TARGET_LABELS)
        if known.any():
            has_accuracy = True
            km = known.values
            t_vals = true_labels[known].astype(int).values
            nn_ok = (nn_pred[km] == t_vals).astype(float)
            sym_ok = (sym_pred[km] == t_vals).astype(float)
            comb_ok = (final_pred[km] == t_vals).astype(float)

            total = len(t_vals)
            nn_pct = float(nn_ok.mean() * 100.0)
            sym_pct = float(sym_ok.mean() * 100.0)
            comb_pct = float(comb_ok.mean() * 100.0)

            nn_sub = f"{int(nn_ok.sum()):,} / {total:,} rows correct"
            sym_sub = f"{int(sym_ok.sum()):,} / {total:,} rows correct"
            comb_sub = f"{int(comb_ok.sum()):,} / {total:,} rows correct"

            fixed_by_sym = int(((nn_ok == 0) & (comb_ok == 1)).sum())
            broken_by_sym = int(((nn_ok == 1) & (comb_ok == 0)).sum())

            steps = np.arange(1, total + 1)
            curve_title = "Cumulative Accuracy Over Rows (%)"
            curve_df = pd.DataFrame({
                "Neural (NN) %": (np.cumsum(nn_ok) / steps) * 100.0,
                "Symbolic Rules %": (np.cumsum(sym_ok) / steps) * 100.0,
                "Combined (Neuro-Symbolic) %": (np.cumsum(comb_ok) / steps) * 100.0,
            })

    support = {
        "n_rows": n_rows,
        "agree_n": int(agree.sum()),
        "agree_pct": float(100.0 * agree.mean()),
        "override_n": int(override.sum()),
        "override_pct": float(100.0 * override.mean()),
        "nn_assist_n": int(nn_assist.sum()),
        "nn_assist_pct": float(100.0 * nn_assist.mean()),
        "conflict_n": int(conflict.sum()),
        "conflict_pct": float(100.0 * conflict.mean()),
        "fixed_by_sym": fixed_by_sym,
        "broken_by_sym": broken_by_sym,
        "rule_text": RULE_DESCRIPTIONS[pred_label],
    }

    return {
        "pred_label": pred_label,
        "fault_name": FAULT_NAMES[pred_label],
        "tech_reason": tech_reason,
        "easy_reason": easy_reason,
        "has_accuracy": has_accuracy,
        "nn_pct": nn_pct,
        "sym_pct": sym_pct,
        "comb_pct": comb_pct,
        "nn_sub": nn_sub,
        "sym_sub": sym_sub,
        "comb_sub": comb_sub,
        "curve_title": curve_title,
        "curve_df": curve_df,
        "support": support,
    }


# ---------------------------------------------------------------------------
# UI Layout — Upload CSV first, then Fault Dashboard
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Fault Checker — Neuro-Symbolic AI", layout="wide")

st.title("Fault Checker")
st.caption("Based on Neuro-Symbolic AI")
st.info(
    "**Trained for Faults:** `0` (Normal Operation)  •  `1` (A/C Feed Ratio Change)  •  "
    "`2` (B Composition Change)  •  `4` (Reactor Cooling Water Temp Step)  •  "
    "`6` (A Feed Loss)  •  `11` (Reactor Cooling Water Temp Random Variation)"
)

top_left, top_right = st.columns([2, 1], vertical_alignment="center")
with top_left:
    uploaded = st.file_uploader("Upload CSV file to detect the type of fault", type=["csv"])
with top_right:
    with st.container(border=True):
        st.caption("Need a fault CSV file first?")
        st.page_link("pages/1_TEP_Simulator.py", label="Open TEP Simulator Page →", use_container_width=True)

if uploaded is not None:
    st.divider()
    st.subheader("Fault Dashboard")

    raw_df = pd.read_csv(uploaded)
    features, true_labels = normalize_tep_csv(raw_df)

    if features is None:
        st.error(
            f"Could not find the 52 required TEP sensor columns (`xmeas_1..41`, `xmv_1..11`). "
            f"Found columns: {list(raw_df.columns[:12])}"
        )
    else:
        with st.spinner("Analyzing CSV with Neuro-Symbolic AI..."):
            res = run_prediction(features, true_labels)

        # Row 1: Fault Number & Name  |  Reason (Technical + Easy English)
        r1_left, r1_right = st.columns(2)
        with r1_left:
            with st.container(border=True):
                st.markdown("#### Fault Number & Name")
                fault_badge = "Normal (0)" if res["pred_label"] == 0 else f"Fault {res['pred_label']}"
                st.markdown(f"## {fault_badge}")
                st.markdown(f"**{res['fault_name']}**")

        with r1_right:
            with st.container(border=True):
                st.markdown("#### Reason")
                st.markdown(f"**Technical (`xmeas` / `xmv`):** {res['tech_reason']}")
                st.markdown(f"**Easy Language (English):** {res['easy_reason']}")

        # Row 2: NN Accuracy % | Symbolic Accuracy % | Combined Accuracy %
        label_suffix = "Accuracy %" if res["has_accuracy"] else "Score / Confidence %"
        a1, a2, a3 = st.columns(3)
        with a1:
            with st.container(border=True):
                st.markdown(f"#### Neural (NN) {label_suffix}")
                st.markdown(f"## {res['nn_pct']:.2f}%")
                st.caption(res["nn_sub"])
        with a2:
            with st.container(border=True):
                st.markdown(f"#### Symbolic {label_suffix}")
                st.markdown(f"## {res['sym_pct']:.2f}%")
                st.caption(res["sym_sub"])
        with a3:
            with st.container(border=True):
                st.markdown(f"#### Combined {label_suffix}")
                st.markdown(f"## {res['comb_pct']:.2f}%")
                st.caption(res["comb_sub"])

        # Row 3: Graphs — Both NN & Symbolic (+ Combined) Over Rows | Bar Comparison
        g_left, g_right = st.columns([1.6, 1])
        with g_left:
            with st.container(border=True):
                st.markdown("#### Graph: NN vs. Symbolic vs. Combined")
                st.caption(res["curve_title"])
                st.line_chart(res["curve_df"], height=260)

        with g_right:
            with st.container(border=True):
                st.markdown("#### Accuracy Comparison")
                bar_title = "Overall Accuracy (%)" if res["has_accuracy"] else "Average Confidence / Score (%)"
                st.caption(bar_title)
                bar_df = pd.DataFrame(
                    {
                        "Score (%)": [res["nn_pct"], res["sym_pct"], res["comb_pct"]],
                    },
                    index=["Neural (NN)", "Symbolic", "Combined"],
                )
                st.bar_chart(bar_df, height=260)

        # Row 4: How Symbolic Rules Support the Prediction
        sup = res["support"]
        with st.container(border=True):
            st.markdown("#### How the Symbolic Rule Supports This Prediction")
            st.markdown(f"**Triggered Rule:** `{sup['rule_text']}`")

            s_cols = st.columns(4)
            s_cols[0].metric("Agreed w/ NN", f"{sup['agree_pct']:.1f}%", f"{sup['agree_n']:,} rows")
            s_cols[1].metric("Symbolic Override", f"{sup['override_pct']:.1f}%", f"{sup['override_n']:,} rows")
            s_cols[2].metric("Conflict Review", f"{sup['conflict_pct']:.1f}%", f"{sup['conflict_n']:,} rows")
            s_cols[3].metric("NN Led (Rules Weak)", f"{sup['nn_assist_pct']:.1f}%", f"{sup['nn_assist_n']:,} rows")

            if res["has_accuracy"]:
                net = sup["fixed_by_sym"] - sup["broken_by_sym"]
                st.write(
                    f"Symbolic logic **verified** the Neural Network on **{sup['agree_pct']:.1f}%** of rows "
                    f"and **directly corrected {sup['fixed_by_sym']:,}** NN mistake(s) "
                    f"(vs. {sup['broken_by_sym']:,} row(s) changed from right to wrong; net **{net:+d}** rows)."
                )
            else:
                st.write(
                    f"Symbolic logic **verified** the Neural Network on **{sup['agree_pct']:.1f}%** of rows, "
                    f"**overrode {sup['override_n']:,}** uncertain NN prediction(s), and added human-readable "
                    f"explanations based on real `xmeas` / `xmv` sensor shifts."
                )

# Footer: Source of training dataset
st.divider()
st.markdown(
    "**Source of Training Dataset:** Tennessee Eastman Process (TEP) benchmark dataset "
    "(`small_tep/` — 57,300 samples across classes `0, 1, 2, 4, 6, 11`, "
    "52 variables `xmeas_1–41` & `xmv_1–11`, 16,500 train / 40,800 test split), "
    "originally introduced by Downs & Vogel (1993) and popularized via the Braatz/Rieth TEP benchmark."
)
