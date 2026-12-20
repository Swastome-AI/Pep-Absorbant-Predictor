import streamlit as st
import pandas as pd
import numpy as np
import re
import time
import streamlit.components.v1 as components

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Pep Absorbant Predictor",
    page_icon="💧",
    layout="wide"
)

st.title("💧 Pep Absorbant Predictor")
st.markdown(
    "Enter a list of peptides to calculate **skin absorption properties**, **transdermal permeability scores**, "
    "and watch **interactive animations** illustrating how each peptide interacts with the skin barrier (*Stratum Corneum*)."
)

# -----------------------------------------------------------------------------
# Biophysical Parameters & Skin Absorption Rules
# -----------------------------------------------------------------------------
AA_WEIGHTS = {
    'A': 89.09, 'R': 174.20, 'N': 132.12, 'D': 133.10, 'C': 121.15,
    'E': 147.13, 'Q': 146.15, 'G': 75.07, 'H': 155.16, 'I': 131.17,
    'L': 131.17, 'K': 146.19, 'M': 149.21, 'F': 165.19, 'P': 115.13,
    'S': 105.09, 'T': 119.12, 'W': 204.23, 'Y': 181.19, 'V': 117.15
}
WATER_MW = 18.015

# Kyte-Doolittle Hydrophobicity Scale (proxy for LogP / lipophilicity)
KD_HYDRO = {
    'I': 4.5, 'V': 4.2, 'L': 3.8, 'F': 2.8, 'C': 2.5,
    'M': 1.9, 'A': 1.8, 'G': -0.4, 'T': -0.7, 'S': -0.8,
    'W': -0.9, 'Y': -1.3, 'P': -1.6, 'H': -3.2, 'E': -3.5,
    'Q': -3.5, 'D': -3.5, 'N': -3.5, 'K': -3.9, 'R': -4.5
}

def calc_mw(seq: str) -> float:
    return sum(AA_WEIGHTS.get(aa, 110.0) for aa in seq) - WATER_MW * (len(seq) - 1)

def calc_net_charge(seq: str) -> int:
    # Approximate charge at skin surface pH (~5.5)
    pos = seq.count("K") + seq.count("R") + seq.count("H")
    neg = seq.count("D") + seq.count("E")
    return pos - neg

def calc_gravy(seq: str) -> float:
    return sum(KD_HYDRO.get(aa, 0.0) for aa in seq) / len(seq)

def calc_skin_absorption(seq: str) -> dict:
    """
    Calculates topical/skin absorption heuristics based on the 500 Dalton Rule,
    lipophilicity (GRAVY / LogP proxy), and net charge at skin pH (~5.5).
    """
    length = len(seq)
    mw = calc_mw(seq)
    gravy = calc_gravy(seq)
    charge = calc_net_charge(seq)
    hydro_pct = sum(seq.count(aa) for aa in "AILMFWV") / length * 100

    # 1. Size / 500 Dalton Rule Score (0 - 40 pts)
    if mw <= 350:
        mw_score = 40.0
    elif mw <= 500:
        mw_score = 40.0 - ((mw - 350) / 150.0) * 10.0
    elif mw <= 1000:
        mw_score = 30.0 - ((mw - 500) / 500.0) * 22.0
    else:
        mw_score = max(2.0, 8.0 - ((mw - 1000) / 2000.0) * 6.0)

    # 2. Lipophilicity / LogP Proxy Score (0 - 35 pts)
    # Optimal lipid bilayer crossing: moderate hydrophobicity (GRAVY between -0.5 and +2.0)
    if -0.5 <= gravy <= 2.0:
        lipo_score = 35.0
    elif -1.5 <= gravy < -0.5:
        lipo_score = 22.0 + (gravy + 1.5) * 13.0
    elif 2.0 < gravy <= 3.5:
        lipo_score = 25.0 + (3.5 - gravy) / 1.5 * 10.0
    else:
        lipo_score = 10.0

    # 3. Charge Compatibility Score (0 - 25 pts)
    # Neutral or slightly cationic (+1) peptides interact favorably with negatively charged skin lipids
    abs_chg = abs(charge)
    if charge in (0, 1):
        charge_score = 25.0
    elif abs_chg <= 2:
        charge_score = 16.0
    elif abs_chg <= 4:
        charge_score = 8.0
    else:
        charge_score = 3.0

    total_score = round(min(100.0, mw_score + lipo_score + charge_score), 1)

    # Determine predicted skin layer reached
    if total_score >= 78:
        penetration = "Deep Epidermis / Upper Dermis"
        depth_pct = 82
        tier = "High Absorption"
        color = "#10b981"  # emerald
    elif total_score >= 52:
        penetration = "Viable Epidermis"
        depth_pct = 54
        tier = "Moderate Absorption"
        color = "#f59e0b"  # amber
    else:
        penetration = "Surface / Stratum Corneum"
        depth_pct = 24
        tier = "Low Absorption (Topical Surface)"
        color = "#ef4444"  # red

    # Estimated Potts-Guy style relative permeability hint
    return {
        "sequence": seq,
        "length": length,
        "mw_da": round(mw, 1),
        "gravy_logp_proxy": round(gravy, 2),
        "net_charge_pH55": charge,
        "hydrophobic_pct": round(hydro_pct, 1),
        "mw_score": round(mw_score, 1),
        "lipo_score": round(lipo_score, 1),
        "charge_score": round(charge_score, 1),
        "absorption_score": total_score,
        "tier": tier,
        "penetration_layer": penetration,
        "depth_pct": depth_pct,
        "color": color
    }

# -----------------------------------------------------------------------------
# HTML/SVG Skin Absorption Animation Component
# -----------------------------------------------------------------------------
def render_skin_animation(row: dict, duration_sec: float = 3.2):
    """Renders a smooth CSS-animated SVG cross-section of skin layers showing peptide entry."""
    seq = row["sequence"]
    score = row["absorption_score"]
    depth_pct = row["depth_pct"]
    color = row["color"]
    layer_name = row["penetration_layer"]
    mw = row["mw_da"]

    # Map depth_pct (24-82) to SVG Y-coordinate (top surface y=40, dermis bottom y=230)
    target_y = int(40 + (depth_pct / 100.0) * 195)
    uid = re.sub(r"[^A-Za-z0-9]", "", seq) + str(int(score * 10))

    html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px;">
      <style>
        @keyframes drop_{uid} {{
          0%   {{ transform: translateY(0px); opacity: 0.2; }}
          15%  {{ opacity: 1; }}
          75%  {{ transform: translateY({target_y - 26}px); opacity: 1; }}
          92%  {{ transform: translateY({target_y - 26}px); opacity: 0.9; }}
          100% {{ transform: translateY(0px); opacity: 0.2; }}
        }}
        .pep-dot-{uid} {{
          animation: drop_{uid} {duration_sec}s ease-in-out infinite;
        }}
        .pep-dot-{uid}-d1 {{ animation-delay: 0.0s; }}
        .pep-dot-{uid}-d2 {{ animation-delay: 0.4s; }}
        .pep-dot-{uid}-d3 {{ animation-delay: 0.8s; }}
      </style>
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
        <div>
          <strong style="font-size:16px; color:#0f172a;">{seq}</strong>
          <span style="font-size:12px; color:#475569; margin-left:8px;">MW: {mw} Da</span>
        </div>
        <span style="background:{color}; color:white; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600;">
          Score: {score}/100 &bull; {layer_name}
        </span>
      </div>
      <svg viewBox="0 0 500 250" width="100%" height="220" style="border-radius:8px; overflow:hidden;">
        <!-- Air / Topical Surface -->
        <rect x="0" y="0" width="500" height="45" fill="#e0f2fe"/>
        <text x="12" y="20" font-size="11" fill="#0369a1" font-weight="600">Topical Application Surface</text>

        <!-- Stratum Corneum (Brick & Mortar barrier) -->
        <rect x="0" y="45" width="500" height="50" fill="#fde68a"/>
        <text x="12" y="65" font-size="11" fill="#92400e" font-weight="600">Stratum Corneum (Lipid Barrier)</text>
        <line x1="0" y1="95" x2="500" y2="95" stroke="#d97706" stroke-width="1.5" stroke-dasharray="5,4"/>

        <!-- Viable Epidermis -->
        <rect x="0" y="95" width="500" height="75" fill="#fed7aa"/>
        <text x="12" y="116" font-size="11" fill="#9a3412" font-weight="600">Viable Epidermis</text>
        <line x1="0" y1="170" x2="500" y2="170" stroke="#c2410c" stroke-width="1.5" stroke-dasharray="5,4"/>

        <!-- Dermis / Hair Follicle Zone -->
        <rect x="0" y="170" width="500" height="80" fill="#fecaca"/>
        <text x="12" y="192" font-size="11" fill="#991b1b" font-weight="600">Upper Dermis &amp; Capillary Zone</text>

        <!-- Target Depth Line -->
        <line x1="150" y1="{target_y}" x2="480" y2="{target_y}" stroke="{color}" stroke-width="2" stroke-dasharray="6,3"/>
        <text x="480" y="{target_y - 5}" text-anchor="end" font-size="10" fill="#0f172a" font-weight="700">
          Est. Penetration Depth
        </text>

        <!-- Animated Peptide Molecules -->
        <g class="pep-dot-{uid} pep-dot-{uid}-d1">
          <circle cx="230" cy="26" r="9" fill="{color}" stroke="white" stroke-width="2"/>
          <text x="230" y="29" text-anchor="middle" font-size="7" fill="white" font-weight="bold">P</text>
        </g>
        <g class="pep-dot-{uid} pep-dot-{uid}-d2">
          <circle cx="300" cy="26" r="8" fill="{color}" stroke="white" stroke-width="2"/>
          <text x="300" y="29" text-anchor="middle" font-size="7" fill="white" font-weight="bold">P</text>
        </g>
        <g class="pep-dot-{uid} pep-dot-{uid}-d3">
          <circle cx="370" cy="26" r="9" fill="{color}" stroke="white" stroke-width="2"/>
          <text x="370" y="29" text-anchor="middle" font-size="7" fill="white" font-weight="bold">P</text>
        </g>
      </svg>
    </div>
    """
    components.html(html, height=285)

# -----------------------------------------------------------------------------
# Sidebar Input
# -----------------------------------------------------------------------------
st.sidebar.header("Input Peptide List")
default_peptides = """GHK
GPH
VPP
GPP
LW
GYYPT
KLYWPRVG
CGSSSGFRVG
VECYGPNRPQF
GIGAVLKVLTTGLPALISWIKRKRQQ"""

input_text = st.sidebar.text_area(
    "Enter one peptide sequence per line:",
    value=default_peptides,
    height=220,
    help="Standard 20 amino acid single-letter codes (A–Y)."
)

uploaded_csv = st.sidebar.file_uploader(
    "Or upload a CSV/TXT file (with a 'sequence' column):",
    type=["csv", "txt"]
)

st.sidebar.header("Animation Controls")
anim_speed = st.sidebar.slider("Animation cycle duration (seconds)", 1.5, 6.0, 3.0, 0.5)

# -----------------------------------------------------------------------------
# Parse & Validate Sequences
# -----------------------------------------------------------------------------
sequences = []
if uploaded_csv is not None:
    if uploaded_csv.name.endswith(".csv"):
        udf = pd.read_csv(uploaded_csv)
        seq_col = next((c for c in udf.columns if c.lower() == "sequence"), udf.columns[0])
        sequences = udf[seq_col].dropna().astype(str).tolist()
    else:
        raw_txt = uploaded_csv.read().decode("utf-8")
        sequences = [line.strip() for line in raw_txt.splitlines() if line.strip()]
else:
    sequences = [line.strip() for line in input_text.splitlines() if line.strip()]

valid_aa = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
cleaned_seqs = []
invalid_seqs = []

for s in sequences:
    s_clean = s.upper().strip()
    if not s_clean:
        continue
    if valid_aa.match(s_clean):
        if s_clean not in cleaned_seqs:
            cleaned_seqs.append(s_clean)
    else:
        invalid_seqs.append(s_clean)

if invalid_seqs:
    st.warning(f"Skipped {len(invalid_seqs)} invalid sequence(s): {', '.join(invalid_seqs[:5])}")

if not cleaned_seqs:
    st.info("Please enter at least one valid peptide sequence in the sidebar.")
    st.stop()

# Run Predictions
results = [calc_skin_absorption(s) for s in cleaned_seqs]
df = pd.DataFrame(results).sort_values("absorption_score", ascending=False).reset_index(drop=True)

# -----------------------------------------------------------------------------
# Main Layout Tabs
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "🎬 Live Absorption Animations",
    "📊 Skin Absorption Scores Table",
    "📈 Comparative Progress Simulation"
])

# --- TAB 1: Individual SVG Animations ---
with tab1:
    st.subheader("Per-Peptide Skin Barrier Penetration Animations")
    st.write(
        "Each animation visualizes predicted penetration depth across the **Stratum Corneum**, "
        "**Viable Epidermis**, and **Upper Dermis** based on the 500-Dalton rule, lipophilicity, and charge."
    )

    cols = st.columns(2)
    for idx, row in df.iterrows():
        with cols[idx % 2]:
            render_skin_animation(row.to_dict(), duration_sec=anim_speed)

# --- TAB 2: Summary Scores & Download ---
with tab2:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unique Peptides", len(df))
    c2.metric("High Absorption (≥78)", int((df["absorption_score"] >= 78).sum()))
    c3.metric("Under 500 Da", int((df["mw_da"] <= 500).sum()))
    c4.metric("Avg Absorption Score", f"{df['absorption_score'].mean():.1f} / 100")

    display_cols = [
        "sequence", "length", "mw_da", "gravy_logp_proxy", "net_charge_pH55",
        "hydrophobic_pct", "mw_score", "lipo_score", "charge_score",
        "absorption_score", "tier", "penetration_layer"
    ]
    st.dataframe(df[display_cols], use_container_width=True)

    csv_out = df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Skin Absorption Scores (CSV)",
        data=csv_out,
        file_name="pep_absorbant_scores.csv",
        mime="text/csv"
    )

# --- TAB 3: Interactive Step-by-Step Progress Bar Animation ---
with tab3:
    st.subheader("Animated Skin Diffusion Race")
    st.write("Click **Run Diffusion Simulation** to watch all peptides diffuse simultaneously from the surface.")

    if st.button("▶ Run Diffusion Simulation"):
        chart_placeholder = st.empty()
        for step in range(0, 101, 4):
            sim_df = df[["sequence", "depth_pct", "tier"]].copy()
            sim_df["Current Penetration (%)"] = np.minimum(sim_df["depth_pct"], step)
            chart_placeholder.bar_chart(
                sim_df.set_index("sequence")["Current Penetration (%)"],
                color="#0ea5e9"
            )
            time.sleep(0.08)
        st.success("Diffusion simulation complete! Smaller, balanced-lipophilicity peptides reached deeper skin layers.")
    else:
        st.bar_chart(df.set_index("sequence")["absorption_score"], color="#10b981")

st.caption(
    "Note: Scores use computational heuristics (500-Dalton rule, Kyte-Doolittle hydrophobicity, and charge at skin pH ~5.5) "
    "for exploratory screening and educational visualization."
)
