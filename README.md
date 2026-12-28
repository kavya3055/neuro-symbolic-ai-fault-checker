# TEP Neuro-Symbolic AI Fault Checker

A beginner-friendly **Neuro-Symbolic AI** fault diagnosis system for the **Tennessee Eastman Process (TEP)** benchmark, combining a trained Keras neural network (`tep_ann_model.keras`) with readable symbolic `IF-THEN` rules.

## Features
- **Fault Checker ([app.py](app.py)):** Upload a TEP CSV file to view:
  - Predicted **Fault Number & Name** (trained for faults `0, 1, 2, 4, 6, 11`)
  - **Dual-language Reason:** technical (`xmeas` / `xmv` z-scores & volatility) + easy English explanation
  - **NN Accuracy %, Symbolic Accuracy %, and Combined Accuracy %**
  - **Comparison graphs** (cumulative accuracy curve over rows + side-by-side bar chart)
  - **Symbolic support breakdown** (`AGREE`, `SYMBOLIC_OVERRIDE`, `CONFLICT_REVIEW`, `NEURAL_ASSISTED`)
- **TEP Simulator ([pages/1_TEP_Simulator.py](pages/1_TEP_Simulator.py)):**
  - Overview of the Tennessee Eastman Process + Process Flow Diagram (`assets/tep_process_flow.jpg`)
  - Live local **pure-Python** physics simulation (no MATLAB required)
  - Download generated fault CSVs to test directly on the Fault Checker page
- **Notebook ([easy_symbolic_ai.ipynb](easy_symbolic_ai.ipynb)):** Step-by-step Neuro-Symbolic AI walkthrough.

## Trained Fault Classes
| Label | Fault |
|---|---|
| `0` | Normal Operation |
| `1` | A/C Feed Ratio Change |
| `2` | B Composition Change |
| `4` | Reactor Cooling Water Temp Step |
| `6` | A Feed Loss |
| `11` | Reactor Cooling Water Temp Random Variation |

## Setup & Run
1. Install dependencies:
   ```bash
   pip install streamlit tensorflow joblib scikit-learn pandas numpy matplotlib
   ```
2. Clone the local pure-Python TEP simulator (used by the Simulator page):
   ```bash
   git clone https://github.com/jkitchin/tennessee-eastman-profbraatz.git
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Dataset Source
Trained on the Tennessee Eastman Process (TEP) benchmark dataset (`small_tep/` — 57,300 samples across classes `0, 1, 2, 4, 6, 11`, 52 variables `xmeas_1–41` and `xmv_1–11`, 16,500 train / 40,800 test split). Originally introduced by Downs & Vogel (1993) and popularized via the Braatz/Rieth TEP benchmark.

> **Note:** `small_tep/` (~64 MB) and `tennessee-eastman-profbraatz/` (nested git repo) are excluded via `.gitignore`.
