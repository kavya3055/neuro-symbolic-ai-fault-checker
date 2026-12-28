"""
TEP Simulator Page — Separate Streamlit Page

1. Heading & overview about the Tennessee Eastman Process (TEP)
2. Note explaining this data is based on old-school fault detection techniques
3. Process Flow Diagram image
4. Live pure-Python physics simulation (no MATLAB required)
5. Download generated CSV to upload on the Fault Checker page
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
LOCAL_TEP_SRC_DIR = BASE_DIR / "tennessee-eastman-profbraatz" / "src"
CLOUD_TEP_REPO_DIR = Path(tempfile.gettempdir()) / "tep_sim_repo"
TEP_REPO_URL = "https://github.com/jkitchin/tennessee-eastman-profbraatz.git"
FLOW_IMG_PATH = BASE_DIR / "assets" / "tep_process_flow.jpg"

FAULT_OPTIONS = {
    0: "Normal Operation",
    1: "A/C Feed Ratio Change",
    2: "B Composition Change",
    4: "Reactor Cooling Water Temp Step",
    6: "A Feed Loss",
    11: "Reactor Cooling Water Temp Random Variation",
}

SIM_DURATION_HOURS = 8.0
SIM_FAULT_START_HOUR = 1.0
SIM_RECORD_INTERVAL = 180  # 180 sec = 3 min (matches small_tep sampling rate)


@st.cache_resource(show_spinner="Setting up pure-Python TEP physics simulator...")
def ensure_tep_src_dir() -> Path:
    """Use local simulator clone if present; otherwise sparse-clone src/tep for cloud deploy."""
    if LOCAL_TEP_SRC_DIR.exists():
        return LOCAL_TEP_SRC_DIR

    cloud_src = CLOUD_TEP_REPO_DIR / "src"
    if (cloud_src / "tep" / "simulator.py").exists():
        return cloud_src

    subprocess.run(
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", TEP_REPO_URL, str(CLOUD_TEP_REPO_DIR)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(CLOUD_TEP_REPO_DIR), "sparse-checkout", "set", "src/tep"],
        check=True,
        capture_output=True,
        text=True,
    )
    return cloud_src


def run_live_simulation(fault_id: int, seed: int = 42):
    tep_src_dir = ensure_tep_src_dir()
    if str(tep_src_dir) not in sys.path:
        sys.path.insert(0, str(tep_src_dir))

    from tep import ControlMode, TEPSimulator

    sim = TEPSimulator(
        random_seed=seed,
        control_mode=ControlMode.CLOSED_LOOP,
        backend="python",
    )
    sim.initialize()

    disturbances = None if fault_id == 0 else {fault_id: (SIM_FAULT_START_HOUR, 1)}
    sim_result = sim.simulate(
        duration_hours=SIM_DURATION_HOURS,
        disturbances=disturbances,
        record_interval=SIM_RECORD_INTERVAL,
    )

    xmeas_cols = [f"xmeas_{i}" for i in range(1, 42)]
    xmv_cols = [f"xmv_{i}" for i in range(1, 12)]

    df = pd.DataFrame(sim_result.measurements, columns=xmeas_cols)
    for i, col in enumerate(xmv_cols):
        df[col] = sim_result.manipulated_vars[:, i]

    df.insert(0, "time_hours", sim_result.time)
    if fault_id == 0:
        df["labels"] = np.zeros(len(df), dtype=int)
    else:
        df["labels"] = np.where(sim_result.time >= SIM_FAULT_START_HOUR, fault_id, 0)

    meta = {
        "fault_id": fault_id,
        "rows": len(df),
        "shutdown": bool(sim_result.shutdown),
        "shutdown_time": sim_result.shutdown_time,
    }
    return df, meta


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------
st.set_page_config(page_title="TEP Simulator", layout="wide")

# 1) Heading & overview about TEP
st.title("Tennessee Eastman Process (TEP) Simulator")
st.write(
    "The **Tennessee Eastman Process (TEP)** is a classic industrial chemical plant benchmark "
    "with **5 major units** (Reactor, Condenser, Vapor-Liquid Separator, Compressor, and Product Stripper), "
    "**41 measured sensor variables (`xmeas_1–41`)**, and **12 manipulated valves (`xmv_1–12`)**. "
    "It is widely used to simulate normal plant operation and standard process faults."
)

# Note: old-school fault detection technique
st.warning(
    "**Note:** This TEP dataset and simulation benchmark are traditionally built for "
    "**old-school (classical) data-driven fault detection techniques** such as "
    "**PCA** (Principal Component Analysis), **PLS** (Partial Least Squares), "
    "**FDA** (Fisher Discriminant Analysis), and **CVA** (Canonical Variate Analysis) — "
    "statistical methods that flag anomalies numerically without giving human-readable explanations. "
    "Our **Fault Checker** page upgrades this by using **Neuro-Symbolic AI** to explain each fault in both "
    "`xmeas`/`xmv` terms and easy English."
)

# 2) Process Flow Diagram image
st.subheader("Process Flow Diagram")
if FLOW_IMG_PATH.exists():
    st.image(str(FLOW_IMG_PATH), caption="Tennessee Eastman Process (TEP) — Process Flow Diagram", use_container_width=True)
else:
    st.info("Process flow image not found at `assets/tep_process_flow.jpg`.")

# 3) Run Simulation
st.divider()
st.subheader("Run Live Simulation")
st.caption(
    "Runs locally using pure Python (no MATLAB or Hugging Face required). "
    "Simulates 8 hours sampled every 3 minutes; selected fault is injected at `t = 1.0 h`."
)

c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
with c1:
    selected_fault = st.selectbox(
        "Select Fault to Simulate",
        options=list(FAULT_OPTIONS.keys()),
        format_func=lambda x: f"{x} — {FAULT_OPTIONS[x]}",
    )
with c2:
    run_clicked = st.button("Run Simulation", type="primary", use_container_width=True)

if run_clicked:
    with st.spinner(f"Simulating Fault {selected_fault} ({FAULT_OPTIONS[selected_fault]})..."):
        try:
            sim_df, sim_meta = run_live_simulation(selected_fault)
            st.session_state["tep_sim_df"] = sim_df
            st.session_state["tep_sim_meta"] = sim_meta
        except Exception as exc:
            st.error(f"Simulation failed: `{exc}`")

# 4) Download CSV
if "tep_sim_df" in st.session_state:
    meta = st.session_state["tep_sim_meta"]
    sim_df = st.session_state["tep_sim_df"]

    msg = (
        f"Simulation complete! Generated **{meta['rows']} rows** for "
        f"**Fault {meta['fault_id']} ({FAULT_OPTIONS[meta['fault_id']]})**."
    )
    if meta["shutdown"]:
        msg += f" Safety shutdown triggered at `t = {meta['shutdown_time']:.2f} h`."
    st.success(msg)

    st.subheader("Download CSV")
    st.download_button(
        label=f"Download tep_fault_{meta['fault_id']}.csv",
        data=sim_df.to_csv(index=False).encode("utf-8"),
        file_name=f"tep_fault_{meta['fault_id']}.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

    with st.expander("Preview generated CSV data"):
        st.dataframe(sim_df.head(15), use_container_width=True, hide_index=True)

    st.page_link("app.py", label="← Go to Fault Checker to upload this CSV")
