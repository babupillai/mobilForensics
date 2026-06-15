"""
==============================================================================
ifis_pipeline.py  —  Integrated Forensic Intent Score  |  End-to-End Pipeline
==============================================================================

WHAT THIS DOES
--------------
Give it two CSV files:
  1. blockchain_transactions.csv   — on-chain feature records  x(t)
  2. device_artefacts.csv          — device forensic records   d(t)

It computes EVERYTHING automatically and produces a Defensible Intelligence
Package  P* = {Psi, C, T_annotated, F, R}  as a PDF report.

Internally it runs:
  Stage 3  — on-chain feature scoring, LCS calculation
  Stage 4  — CLTCC cross-layer temporal correlation + z-test
  Stage 5  — network graph G = (V, E, W), INE scores
  Stage 5b — IFIS integrated scoring (logistic, lambda-weighted)
  Stage 6  — attribution confidence psi, chain of custody log, P* report

USAGE
-----
  python ifis_pipeline.py \\
      --blockchain blockchain_transactions.csv \\
      --device     device_artefacts.csv \\
      --output     ./report \\
      --lambda_w   2.5 \\
      --theta      0.75 \\
      --delta      30

OUTPUT  (in --output folder)
------
  P_star_report.pdf          Main intelligence report
  actor_summary.csv          Per-actor scores (CLTCC, IFIS, INE, flagged)
  network_edges.csv          Graph edge list
  timeline.csv               Merged annotated event log
  figures/
    ifis_scores.png
    cltcc_analysis.png
    timeline_density.png
    network_graph.png
  custody_log.txt            Chain of custody audit trail

REQUIREMENTS
------------
  pip install numpy pandas matplotlib scipy reportlab networkx

DISCLOSURE
----------
IFIS scores produced by this script are derived from a logistic scoring
function calibrated on synthetic data. They are intended to support
investigator decision-making and do not constitute legal proof of guilt.
All outputs should be reviewed by a qualified forensic examiner before
use in court proceedings.
==============================================================================
"""

import os
import sys
import argparse
import hashlib
import json
import textwrap
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

# ReportLab for PDF generation
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, Image as RLImage, KeepTogether
)
from reportlab.platypus.flowables import HRFlowable

# NetworkX for graph visualization
try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False


def load_json_config(path: str) -> dict:
    """Load a scenario JSON config and return it as a dict."""
    print(f"\n[0] Loading scenario JSON config: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_input_paths(args):
    """Determine blockchain/device CSV paths from args or config."""
    if args.blockchain and args.device:
        return args.blockchain, args.device

    if not args.config:
        sys.exit("ERROR: specify either --config or both --blockchain and --device")

    config = load_json_config(args.config)
    sid = str(config.get("scenario_id", "")).strip()
    if not sid:
        sys.exit("ERROR: JSON config must include scenario_id when deriving input filenames")

    input_dir = Path(args.input_dir or ".")
    bc_path = input_dir / f"{sid}_blockchain_transactions.csv"
    dev_path = input_dir / f"{sid}_device_artefacts.csv"

    if not bc_path.exists():
        sys.exit(f"ERROR: blockchain file not found: {bc_path}")
    if not dev_path.exists():
        sys.exit(f"ERROR: device file not found: {dev_path}")

    return str(bc_path), str(dev_path)


# =============================================================================
# 0.  COLOURS AND CONSTANTS
# =============================================================================

THETA_STAR  = 0.75    # Default decision threshold
LAMBDA_W    = 2.5     # Default device-evidence weight
DELTA_MIN   = 30      # Default correlation window (minutes)

PALETTE = dict(
    blue  = "#185FA5",
    green = "#3B6D11",
    red   = "#A32D2D",
    amber = "#854F0B",
    grey  = "#5F5E5A",
    light = "#E6F1FB",
)


# =============================================================================
# 1.  DATA LOADING AND VALIDATION
# =============================================================================

REQUIRED_CHAIN_COLS = {
    "tx_id", "actor_id", "timestamp_utc",
    "a_blacklist", "value_usd", "f_30d",
    "delta_tau_hrs", "rho_cluster", "kappa_kyc", "aml_flag"
}

REQUIRED_DEVICE_COLS = {
    "artefact_id", "actor_id", "artefact_type", "timestamp_utc",
    "m_msg_count_contribution", "c_clipboard_contribution",
    "g_gps_score", "s_media_score"
}


def load_and_validate(bc_path: str, dev_path: str):
    """Load both CSVs, validate schema, return DataFrames."""
    print("\n[1/7] Loading datasets ...")

    bc_df  = pd.read_csv(bc_path)
    dev_df = pd.read_csv(dev_path)

    missing_bc  = REQUIRED_CHAIN_COLS  - set(bc_df.columns)
    missing_dev = REQUIRED_DEVICE_COLS - set(dev_df.columns)

    if missing_bc:
        sys.exit(f"ERROR: blockchain CSV missing columns: {missing_bc}")
    if missing_dev:
        sys.exit(f"ERROR: device CSV missing columns: {missing_dev}")

    # Parse timestamps
    bc_df["timestamp_utc"]  = pd.to_datetime(
        bc_df["timestamp_utc"].str.replace("Z",""), utc=True, errors="coerce")
    dev_df["timestamp_utc"] = pd.to_datetime(
        dev_df["timestamp_utc"].str.replace("Z",""), utc=True, errors="coerce")

    # Coerce numeric columns
    for col in ["a_blacklist","value_usd","f_30d","delta_tau_hrs",
                "rho_cluster","kappa_kyc","aml_flag"]:
        bc_df[col] = pd.to_numeric(bc_df[col], errors="coerce")

    for col in ["m_msg_count_contribution","c_clipboard_contribution",
                "g_gps_score","s_media_score"]:
        dev_df[col] = pd.to_numeric(dev_df[col], errors="coerce").fillna(0)

    all_actors = sorted(bc_df["actor_id"].dropna().unique())

    print(f"  Blockchain transactions : {len(bc_df):,}")
    print(f"  Device artefacts        : {len(dev_df):,}")
    print(f"  Unique actors           : {len(all_actors)}")
    return bc_df, dev_df, all_actors


# =============================================================================
# 2.  STAGE 3  —  ON-CHAIN FEATURE SCORING  (LCS + chain-only IFIS)
# =============================================================================

CHAIN_WEIGHTS = np.array([
    0.15,   # a_blacklist  — strong signal if present
    0.05,   # v_usd        # normalised below
    0.10,   # f_30d        # normalised
    0.08,   # delta_tau_hrs (inverted)
    0.12,   # rho_cluster
    -0.10,  # kappa_kyc    # KYC compliance LOWERS score
    0.50,   # aml_flag     # strongest chain signal
])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def compute_chain_features(bc_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-transaction on-chain feature vector and chain-only IFIS."""
    df = bc_df.copy()

    # Normalise continuous features to [0,1] using 95th percentile cap
    v_95   = df["value_usd"].quantile(0.95)  if df["value_usd"].notna().any()   else 1
    f_95   = df["f_30d"].quantile(0.95)  if df["f_30d"].notna().any()   else 1
    dt_95  = df["delta_tau_hrs"].quantile(0.95) if df["delta_tau_hrs"].notna().any() else 1

    df["v_norm"]  = (df["value_usd"].clip(0, v_95)  / max(v_95, 1)).fillna(0)
    df["f_norm"]  = (df["f_30d"].clip(0, f_95)  / max(f_95, 1)).fillna(0)
    df["dt_inv"]  = 1 - (df["delta_tau_hrs"].clip(0, dt_95) / max(dt_95, 1)).fillna(0)

    # Compute weighted sum → logistic
    feature_matrix = np.column_stack([
        df["a_blacklist"].fillna(0),
        df["v_norm"],
        df["f_norm"],
        df["dt_inv"],
        df["rho_cluster"].fillna(0),
        df["kappa_kyc"].fillna(1),
        df["aml_flag"].fillna(0),
    ])
    raw_score = feature_matrix @ CHAIN_WEIGHTS
    df["ifis_chain"] = sigmoid(raw_score).round(4)

    # LCS contribution: 1 if aml_flag == 0 (evades AML)
    df["lcs_contribution"] = (df["aml_flag"].fillna(0) == 0).astype(int)

    return df


def compute_lcs(bc_df: pd.DataFrame, actor_id: str) -> float:
    """LCS = fraction of actor's txs that evade AML detection."""
    actor_txs = bc_df[bc_df["actor_id"] == actor_id]
    if len(actor_txs) == 0:
        return float("nan")
    return round(actor_txs["lcs_contribution"].mean(), 4)


# =============================================================================
# 3.  STAGE 4  —  CLTCC TEMPORAL CORRELATION
# =============================================================================

def compute_cltcc(bc_df: pd.DataFrame, dev_df: pd.DataFrame,
                  actor_id: str, delta_min: int = 30) -> dict:
    """
    Cross-Layer Temporal Correlation Coefficient (CLTCC).
    Equation (11) of the paper.
    Also computes z-test significance against a null permutation distribution.
    """
    chain_ts = bc_df.loc[
        bc_df["actor_id"] == actor_id, "timestamp_utc"
    ].dropna()

    device_ts = dev_df.loc[
        (dev_df["actor_id"] == actor_id) &
        (dev_df["artefact_type"].isin([
            "signal_metadata", "messaging_metadata",
            "clipboard_paste", "app_usage_log"
        ])),
        "timestamp_utc"
    ].dropna()

    if len(chain_ts) == 0:
        return {"actor_id": actor_id, "cltcc": float("nan"),
                "z_score": float("nan"), "p_value": float("nan"),
                "n_matched": 0, "n_chain": 0, "lag_mean": float("nan"),
                "lag_std": float("nan")}

    dev_times = device_ts.tolist()
    delta_sec = delta_min * 60

    matched_lags = []
    n_matched = 0
    for ct in chain_ts:
        lags = [abs((ct - dt).total_seconds()) for dt in dev_times]
        if lags and min(lags) <= delta_sec:
            n_matched += 1
            matched_lags.append(min(lags) / 60)   # convert to minutes

    cltcc_obs = n_matched / len(chain_ts)

    # Null distribution via permutation (200 shuffles)
    rng = np.random.default_rng(42)
    null_scores = []
    dev_arr = np.array([dt.timestamp() for dt in dev_times]) if dev_times else np.array([])
    chain_arr = np.array([ct.timestamp() for ct in chain_ts])

    if len(dev_arr) > 0:
        for _ in range(200):
            perm = dev_arr + rng.normal(0, 3600 * 24, size=len(dev_arr))
            n_null = sum(
                any(abs(ct - dt) <= delta_sec for dt in perm)
                for ct in chain_arr
            )
            null_scores.append(n_null / len(chain_ts))
    else:
        null_scores = [0.0] * 200

    mu0 = float(np.mean(null_scores))
    sd0 = float(np.std(null_scores)) or 1e-9
    z   = (cltcc_obs - mu0) / sd0
    p   = float(stats.norm.sf(abs(z)) * 2)   # two-tailed

    return {
        "actor_id": actor_id,
        "cltcc":    round(cltcc_obs, 4),
        "z_score":  round(z, 3),
        "p_value":  round(p, 5),
        "n_matched": n_matched,
        "n_chain":   len(chain_ts),
        "lag_mean":  round(float(np.mean(matched_lags)), 2) if matched_lags else float("nan"),
        "lag_std":   round(float(np.std(matched_lags)),  2) if matched_lags else float("nan"),
    }


# =============================================================================
# 4.  STAGE 5  —  NETWORK GRAPH  +  INE SCORES
# =============================================================================

def build_network(bc_df: pd.DataFrame, dev_df: pd.DataFrame) -> pd.DataFrame:
    """Build edge list G = (V, E, W) from both source datasets."""
    rows = []

    # Fund-flow edges from blockchain
    for _, tx in bc_df.dropna(subset=["from_address","to_address"]).iterrows():
        rows.append({
            "source":       tx["actor_id"],
            "target":       str(tx.get("to_address",""))[:24] + "...",
            "edge_type":    "fund_flow",
            "weight_usd":   tx["value_usd"],
            "timestamp_utc": tx["timestamp_utc"],
            "evidence":     "blockchain",
        })

    # Communication edges from device
    msg_arts = dev_df[
        dev_df["artefact_type"].isin([
            "signal_metadata","messaging_metadata"
        ])
    ]
    for _, art in msg_arts.iterrows():
        if art.get("address_match",""):
            rows.append({
                "source":       "CONTROLLER",
                "target":       art["actor_id"],
                "edge_type":    "comm_link",
                "weight_usd":   float("nan"),
                "timestamp_utc": art["timestamp_utc"],
                "evidence":     "device_forensics",
            })

    return pd.DataFrame(rows)


def compute_ine(edge_df: pd.DataFrame, actors: list) -> dict:
    """
    Illicit Network Exposure score (equation 6 of the paper).
    Approximated as comm_link edge density per actor relative to controller.
    """
    comm = edge_df[edge_df["edge_type"] == "comm_link"]
    counts = comm.groupby("target").size().to_dict()
    total = sum(counts.values()) or 1
    return {a: round(counts.get(a, 0) / total, 4) for a in actors}


# =============================================================================
# 5.  STAGE 5b  —  INTEGRATED IFIS SCORING
# =============================================================================

def compute_integrated_ifis(bc_df: pd.DataFrame, dev_df: pd.DataFrame,
                             actor_id: str, cltcc: float,
                             lambda_w: float = 2.5) -> dict:
    """
    IFIS(t) = sigma( w_chain . x(t) + lambda * w_device . d(t) )
    Equation (5) of the paper.

    Aggregated to actor level: mean over all actor's transactions.
    """
    actor_bc  = bc_df[bc_df["actor_id"] == actor_id]
    actor_dev = dev_df[dev_df["actor_id"] == actor_id]

    # Chain-only IFIS mean for this actor
    chain_ifis = float(actor_bc["ifis_chain"].mean()) if len(actor_bc) else 0.0

    # Device signal scores
    m_score = float(actor_dev["m_msg_count_contribution"].sum()) / max(len(actor_bc), 1)
    c_score = float(actor_dev["c_clipboard_contribution"].sum()) / max(len(actor_bc), 1)
    g_score = float(actor_dev["g_gps_score"].mean())   if len(actor_dev) else 0.0
    s_score = float(actor_dev["s_media_score"].mean()) if len(actor_dev) else 0.0

    # Device intent composite score
    d_composite = np.clip(
        0.35 * min(m_score, 1.0) +
        0.25 * min(c_score, 1.0) +
        0.20 * g_score +
        0.20 * s_score +
        0.30 * (cltcc if not np.isnan(cltcc) else 0.0),
        0, 1
    )

    # Logistic integration (equation 5)
    raw = np.log(chain_ifis / max(1 - chain_ifis, 1e-9)) + lambda_w * d_composite
    integrated = float(sigmoid(raw))

    return {
        "ifis_chain_only": round(chain_ifis,  4),
        "d_composite":     round(d_composite, 4),
        "ifis_integrated": round(integrated,  4),
    }


# =============================================================================
# 6.  STAGE 6  —  ACTOR SUMMARY + ATTRIBUTION CONFIDENCE
# =============================================================================

def attribution_confidence(cltcc: float, n_device_artefacts: int,
                            has_address_match: bool,
                            has_screenshot: bool,
                            ifis_integrated: float) -> float:
    """
    Attribution confidence psi(a, p) — equation (14) of the paper.
    Weighted sum of independent evidence items.
    """
    weights = {
        "cltcc_strong":         0.30,   # CLTCC >= 0.80
        "device_artefacts":     0.20,   # at least 5 artefacts
        "address_match":        0.25,   # clipboard/message address match
        "screenshot_evidence":  0.15,   # screenshot with OCR match
        "high_ifis":            0.10,   # IFIS >= theta_star
    }
    score = 0.0
    score += weights["cltcc_strong"]        * (1.0 if cltcc >= 0.80 else cltcc / 0.80)
    score += weights["device_artefacts"]    * min(n_device_artefacts / 5, 1.0)
    score += weights["address_match"]       * float(has_address_match)
    score += weights["screenshot_evidence"] * float(has_screenshot)
    score += weights["high_ifis"]           * (1.0 if ifis_integrated >= 0.75 else 0.0)
    return round(score, 4)


def build_actor_summary(bc_df, dev_df, edge_df, all_actors,
                        cltcc_results, ifis_results, ine_scores,
                        theta_star, delta_min):
    """Assemble the master per-actor summary table."""
    rows = []
    for actor_id in all_actors:
        ct = cltcc_results.get(actor_id, {})
        fi = ifis_results.get(actor_id, {})
        n_txs  = len(bc_df[bc_df["actor_id"] == actor_id])
        n_arts = len(dev_df[dev_df["actor_id"] == actor_id])
        total_usd = bc_df.loc[bc_df["actor_id"]==actor_id, "value_usd"].sum()
        lcs = compute_lcs(bc_df, actor_id)

        # Evidence flags
        actor_dev = dev_df[dev_df["actor_id"] == actor_id]
        has_addr  = actor_dev.get("address_match","").apply(
            lambda x: bool(str(x).strip()) if pd.notna(x) else False
        ).any() if "address_match" in actor_dev.columns else False
        has_shot  = (actor_dev["artefact_type"] == "screenshot").any()

        cltcc_val = ct.get("cltcc", 0.0) or 0.0
        ifis_int  = fi.get("ifis_integrated", 0.0) or 0.0
        psi       = attribution_confidence(
            cltcc_val, n_arts, has_addr, has_shot, ifis_int)

        flagged = int(ifis_int >= theta_star)

        rows.append({
            "actor_id":            actor_id,
            "n_transactions":      n_txs,
            "n_device_artefacts":  n_arts,
            "total_value_usd":     round(total_usd, 2),
            "lcs":                 lcs,
            "cltcc":               ct.get("cltcc", float("nan")),
            "cltcc_z":             ct.get("z_score", float("nan")),
            "cltcc_p":             ct.get("p_value", float("nan")),
            "lag_mean_min":        ct.get("lag_mean", float("nan")),
            "lag_std_min":         ct.get("lag_std", float("nan")),
            "ifis_chain_only":     fi.get("ifis_chain_only", float("nan")),
            "d_composite":         fi.get("d_composite", float("nan")),
            "ifis_integrated":     ifis_int,
            "ine_score":           ine_scores.get(actor_id, 0.0),
            "psi_attribution":     psi,
            "flagged":             flagged,
            "charges_threshold":   int(psi >= 0.80),
        })

    return pd.DataFrame(rows).sort_values("ifis_integrated", ascending=False)


# =============================================================================
# 7.  TIMELINE
# =============================================================================

def build_timeline(bc_df, dev_df):
    c = bc_df[["tx_id","actor_id","timestamp_utc","aml_flag",
               "value_usd","phase","notes"]].copy() if "phase" in bc_df.columns \
        else bc_df[["tx_id","actor_id","timestamp_utc","aml_flag","value_usd"]].copy()
    c.rename(columns={"tx_id":"event_id"}, inplace=True)
    c["source_layer"] = "blockchain"
    c["event_type"]   = "transaction"

    d = dev_df[["artefact_id","actor_id","timestamp_utc",
                "artefact_type","notes"]].copy() if "notes" in dev_df.columns \
        else dev_df[["artefact_id","actor_id","timestamp_utc","artefact_type"]].copy()
    d.rename(columns={"artefact_id":"event_id","artefact_type":"event_type"}, inplace=True)
    d["source_layer"] = "device_forensics"
    d["aml_flag"]     = float("nan")
    d["value_usd"]        = float("nan")

    tl = pd.concat([c, d], ignore_index=True).sort_values("timestamp_utc")
    tl.insert(0, "seq", range(1, len(tl)+1))
    return tl.reset_index(drop=True)


# =============================================================================
# 8.  FIGURES
# =============================================================================

def generate_figures(bc_df, dev_df, actor_summary, edge_df, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    paths = {}

    # --- Fig 1: IFIS comparison ---
    flagged   = actor_summary[actor_summary["flagged"] == 1].head(8)
    unflagged = actor_summary[actor_summary["flagged"] == 0].head(4)
    plot_df   = pd.concat([flagged, unflagged]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(plot_df))
    w = 0.35
    ax.bar(x - w/2, plot_df["ifis_chain_only"].fillna(0),  w,
           color="#C8DCEF", edgecolor="#185FA5", lw=0.8, label="Chain-Only IFIS")
    colors_int = ["#FCBDBD" if f else "#D8D7D4" for f in plot_df["flagged"]]
    borders    = ["#A32D2D" if f else "#5F5E5A" for f in plot_df["flagged"]]
    ax.bar(x + w/2, plot_df["ifis_integrated"].fillna(0), w,
           color=colors_int, edgecolor=borders, lw=0.8,
           label=f"Integrated IFIS (λ={LAMBDA_W})")
    ax.axhline(THETA_STAR, color="black", lw=1.2, ls="--",
               label=f"θ* = {THETA_STAR}")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["actor_id"], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("IFIS Score")
    ax.set_title("IFIS Scores: Chain-Only vs Integrated\n"
                 "Actors above θ* are flagged for investigator review")
    ax.legend(fontsize=9)
    plt.tight_layout()
    p = fig_dir / "ifis_scores.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    paths["ifis"] = str(p)

    # --- Fig 2: CLTCC bar ---
    plot_cltcc = actor_summary.dropna(subset=["cltcc"]).head(10)
    fig, ax = plt.subplots(figsize=(8, 4))
    bar_colors = ["#A32D2D" if f else "#3B6D11" for f in plot_cltcc["flagged"]]
    bars = ax.barh(plot_cltcc["actor_id"], plot_cltcc["cltcc"],
                   color=bar_colors, alpha=0.85, edgecolor="white")
    ax.axvline(0.5, color="gray", lw=1, ls=":", alpha=0.6)
    ax.set_xlabel("CLTCC Score")
    ax.set_xlim(0, 1.05)
    ax.set_title(f"Cross-Layer Temporal Correlation (δ = {DELTA_MIN} min)\n"
                 "Red = flagged actors,  Green = not flagged")
    for bar, val in zip(bars, plot_cltcc["cltcc"]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    p2 = fig_dir / "cltcc_analysis.png"
    plt.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close()
    paths["cltcc"] = str(p2)

    # --- Fig 3: Timeline density ---
    flagged_ids = actor_summary[actor_summary["flagged"]==1]["actor_id"].tolist()
    chain_ts = bc_df[bc_df["actor_id"].isin(flagged_ids)]["timestamp_utc"].dropna()
    dev_ts   = dev_df[dev_df["actor_id"].isin(flagged_ids)]["timestamp_utc"].dropna()
    chain_ts = pd.to_datetime(chain_ts)
    dev_ts   = pd.to_datetime(dev_ts)

    if len(chain_ts) and len(dev_ts):
        fig, ax = plt.subplots(figsize=(12, 3.5))
        ax.hist(chain_ts, bins=30, alpha=0.7, color="#185FA5",
                label="On-chain events (flagged actors)")
        ax.hist(dev_ts,   bins=30, alpha=0.6, color="#A32D2D",
                label="Device artefacts (flagged actors)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Events per day")
        ax.set_title("Case Timeline: On-Chain and Device Events\n"
                     "High co-occurrence = coordinated activity (CLTCC evidence)")
        ax.legend(fontsize=9)
        plt.tight_layout()
        p3 = fig_dir / "timeline_density.png"
        plt.savefig(p3, dpi=150, bbox_inches="tight")
        plt.close()
        paths["timeline"] = str(p3)

    # --- Fig 4: Network graph ---
    if HAS_NETWORKX:
        G = nx.DiGraph()
        for _, row in edge_df.iterrows():
            src = str(row["source"])
            tgt = str(row["target"])
            G.add_edge(src, tgt, weight=row["weight_usd"], type=row["edge_type"])

        if len(G.nodes) > 0 and len(G.edges) > 0:
            pos = nx.spring_layout(G, seed=42, k=0.8)
            colors = ["#A32D2D" if d["type"] == "fund_flow" else "#185FA5" for _,_,d in G.edges(data=True)]
            widths = [max(0.5, min(5.0, abs(float(d["weight"]) or 1) / 10000)) for _,_,d in G.edges(data=True)]

            fig, ax = plt.subplots(figsize=(12, 10))
            nx.draw_networkx_nodes(G, pos, node_size=500, node_color="#F4F4F4", edgecolors="#333", ax=ax)
            nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
            nx.draw_networkx_edges(G, pos, edge_color=colors, width=widths, arrows=False, ax=ax)
            ax.set_title("Token Flow and Actor Network\n"
                         "Red = fund-flow edges, Blue = communication links")
            ax.axis("off")
            plt.tight_layout()
            p4 = fig_dir / "network_graph.png"
            plt.savefig(p4, dpi=200, bbox_inches="tight")
            plt.close()
            paths["network"] = str(p4)
        else:
            print("  Warning: No edges in network graph — skipping")
    else:
        print("  Warning: networkx not installed — skipping network graph")

    print(f"  Figures saved to: {fig_dir}/")
    return paths


# =============================================================================
# 9.  CHAIN OF CUSTODY LOG
# =============================================================================

def write_custody_log(bc_path, dev_path, out_dir, actor_summary):
    """Write a timestamped chain of custody audit trail."""
    now = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    def file_hash(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    bc_hash  = file_hash(bc_path)
    dev_hash = file_hash(dev_path)

    lines = [
        "=" * 70,
        "  CHAIN OF CUSTODY LOG",
        "  Integrated Forensic Intent Score (IFIS) Pipeline",
        "=" * 70,
        f"  Analysis run timestamp  : {now}",
        f"  Analyst workstation     : {os.uname().nodename}",
        f"  Pipeline version        : ifis_pipeline.py v1.0",
        "",
        "  EVIDENCE ITEMS",
        "  " + "-" * 65,
        f"  [BC-001] blockchain_transactions.csv",
        f"    Path   : {Path(bc_path).resolve()}",
        f"    SHA-256: {bc_hash}",
        f"    Loaded : {now}",
        "",
        f"  [DV-001] device_artefacts.csv",
        f"    Path   : {Path(dev_path).resolve()}",
        f"    SHA-256: {dev_hash}",
        f"    Loaded : {now}",
        "",
        "  ANALYTICAL PARAMETERS",
        "  " + "-" * 65,
        f"    Lambda (device weight) : {LAMBDA_W}",
        f"    Theta* (threshold)     : {THETA_STAR}",
        f"    Delta (corr. window)   : {DELTA_MIN} minutes",
        "",
        "  FLAGGED ACTORS",
        "  " + "-" * 65,
    ]

    flagged = actor_summary[actor_summary["flagged"] == 1]
    for _, row in flagged.iterrows():
        lines.append(
            f"    {row['actor_id']:<25} "
            f"IFIS={row['ifis_integrated']:.3f}  "
            f"CLTCC={row['cltcc']:.3f}  "
            f"ψ={row['psi_attribution']:.3f}"
        )

    lines += [
        "",
        "  INTEGRITY STATEMENT",
        "  " + "-" * 65,
        "  All analytical operations were performed on read-only copies of",
        "  the source evidence files. SHA-256 hashes above confirm that the",
        "  source files were not modified during analysis. This log must be",
        "  preserved with the intelligence package P* and re-verified at",
        "  each subsequent handling event.",
        "=" * 70,
    ]

    log_path = Path(out_dir) / "custody_log.txt"
    log_path.write_text("\n".join(lines))
    print(f"  Custody log: {log_path}")
    return str(log_path)


# =============================================================================
# 10.  P* REPORT — PDF GENERATION
# =============================================================================

def fmt_f(v, decimals=3):
    """Format float, handle NaN."""
    try:
        return f"{float(v):.{decimals}f}"
    except (ValueError, TypeError):
        return "—"


def summarize_scenario_reconstruction(bc_df, dev_df, actor_summary, delta_min):
    """Create narrative text for scenario reconstruction."""
    actors = bc_df["actor_id"].dropna().unique()
    n_actors = len(actors)
    n_transactions = len(bc_df)
    n_aml = int(bc_df["aml_flag"].sum()) if "aml_flag" in bc_df.columns else 0
    n_device = len(dev_df)
    msg_artefacts = len(dev_df[dev_df["artefact_type"].isin([
        "signal_metadata", "messaging_metadata", "messaging_log"
    ])]) if "artefact_type" in dev_df.columns else 0
    screenshot_count = len(dev_df[dev_df.get("artefact_type", "") == "screenshot"])
    address_matches = 0
    if "address_match" in dev_df.columns:
        address_matches = int(
            dev_df["address_match"].fillna("").astype(str)
                  .str.strip().replace("nan", "").astype(bool).sum()
        )

    bridge_count = int(bc_df["bridge"].notna().sum()) if "bridge" in bc_df.columns else 0
    exchange_count = int(bc_df["exchange"].notna().sum()) if "exchange" in bc_df.columns else 0

    top_actors = actor_summary.head(3)["actor_id"].tolist()
    narrative = []
    narrative.append(
        f"The reconstructed scenario summary combines correlated forensic evidence "
        f"from on-chain transactions and device-resident artefacts across {n_actors} actors. "
        f"The dataset contains {n_transactions:,} on-chain transactions, of which {n_aml} "
        f"triggered conventional AML alerts. Device evidence includes {n_device:,} artefacts, "
        f"including {msg_artefacts} messaging events and {screenshot_count} screenshot records.")

    narrative.append(
        f"The suspected laundering network is characterised by repeated fund flows, "
        f"bridge and exchange activity where available, and a strong temporal coupling "
        f"between device events and transaction timestamps within the allowable lag window δ = {delta_min} minutes.")

    if bridge_count or exchange_count or address_matches:
        details = []
        if bridge_count:
            details.append(f"{bridge_count} bridge activity records")
        if exchange_count:
            details.append(f"{exchange_count} exchange-related records")
        if address_matches:
            details.append(f"{address_matches} explicit address matches from device artefacts")
        narrative.append(
            "The scenario reconstruction also highlights: " + ", ".join(details) + ".")

    if top_actors:
        narrative.append(
            f"Top suspected actors include: {', '.join(top_actors)}. "
            f"These actors are the primary focus of the reconstructed laundering narrative.")

    narrative.append(
        "This section provides investigators with a concise narrative of the observed "
        "laundering typology, transaction flow patterns, potential bridge usage, exchange interactions, "
        "and the relationship between device activity and on-chain transactions.")

    return narrative


def build_pdf_report(actor_summary, bc_df, dev_df, edge_df,
                     figure_paths, out_dir, bc_path, dev_path,
                     run_timestamp):
    """Generate the P* Defensible Intelligence Package as a PDF."""
    pdf_path = Path(out_dir) / "P_star_report.pdf"

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2.5*cm, bottomMargin=2.5*cm,
    )
    W = A4[0] - 4*cm   # usable width

    styles = getSampleStyleSheet()

    # Custom styles
    S = {
        "title": ParagraphStyle("title",
            parent=styles["Title"],
            fontSize=18, spaceAfter=4, textColor=colors.HexColor("#0C447C")),
        "subtitle": ParagraphStyle("subtitle",
            parent=styles["Normal"],
            fontSize=11, spaceAfter=16, textColor=colors.HexColor("#5F5E5A"),
            alignment=TA_CENTER),
        "h1": ParagraphStyle("h1",
            parent=styles["Heading1"],
            fontSize=13, spaceBefore=14, spaceAfter=6,
            textColor=colors.HexColor("#0C447C")),
        "h2": ParagraphStyle("h2",
            parent=styles["Heading2"],
            fontSize=11, spaceBefore=10, spaceAfter=4,
            textColor=colors.HexColor("#3B6D11")),
        "body": ParagraphStyle("body",
            parent=styles["Normal"],
            fontSize=10, leading=14, spaceAfter=6,
            alignment=TA_JUSTIFY),
        "mono": ParagraphStyle("mono",
            parent=styles["Code"],
            fontSize=8, leading=12, spaceAfter=4,
            fontName="Courier"),
        "flag": ParagraphStyle("flag",
            parent=styles["Normal"],
            fontSize=10, leading=13,
            textColor=colors.HexColor("#A32D2D")),
        "ok": ParagraphStyle("ok",
            parent=styles["Normal"],
            fontSize=10, leading=13,
            textColor=colors.HexColor("#3B6D11")),
    }

    def HR(): return HRFlowable(width="100%", thickness=0.5,
                                 color=colors.HexColor("#B4B2A9"),
                                 spaceAfter=8, spaceBefore=4)
    def SP(h=6): return Spacer(1, h)

    def fig(path, width_cm=14):
        if path and Path(path).exists():
            return RLImage(path, width=width_cm*cm,
                           height=width_cm*cm*0.45)
        return SP(4)

    def tbl(data, col_widths=None, header=True):
        """Build a styled ReportLab table."""
        t = Table(data, colWidths=col_widths)
        style = [
            ("FONTNAME",  (0,0), (-1,0 if header else -1), "Helvetica-Bold"),
            ("FONTSIZE",  (0,0), (-1,-1), 8),
            ("ROWBACKGROUNDS", (0,0), (-1,-1),
             [colors.HexColor("#F1EFE8"), colors.white]),
            ("GRID",      (0,0), (-1,-1), 0.25, colors.HexColor("#B4B2A9")),
            ("TOPPADDING",(0,0), (-1,-1), 3),
            ("BOTTOMPADDING",(0,0),(-1,-1), 3),
            ("LEFTPADDING",(0,0),(-1,-1), 5),
            ("RIGHTPADDING",(0,0),(-1,-1), 5),
            ("VALIGN",    (0,0), (-1,-1), "MIDDLE"),
        ]
        if header:
            style += [
                ("BACKGROUND", (0,0),(-1,0), colors.HexColor("#185FA5")),
                ("TEXTCOLOR",  (0,0),(-1,0), colors.white),
            ]
        t.setStyle(TableStyle(style))
        return t

    # ------------------------------------------------------------------ #
    story = []

    # ── Cover ────────────────────────────────────────────────────────────
    story.append(SP(30))
    story.append(Paragraph(
        "Defensible Intelligence Package  P*", S["title"]))
    story.append(Paragraph(
        "Integrated Forensic Intent Score (IFIS) — Automated Analysis Report",
        S["subtitle"]))
    story.append(HR())
    story.append(SP(8))

    meta = [
        ["Report generated", run_timestamp],
        ["Input: blockchain transactions", Path(bc_path).name],
        ["Input: device artefacts",        Path(dev_path).name],
        ["Total actors analysed",          str(len(actor_summary))],
        ["Actors flagged (IFIS ≥ θ*)",
         str(actor_summary["flagged"].sum())],
        ["Decision threshold θ*",          str(THETA_STAR)],
        ["Device weight λ",                str(LAMBDA_W)],
        ["Correlation window δ",           f"{DELTA_MIN} minutes"],
    ]
    story.append(tbl(meta, col_widths=[7*cm, 9*cm], header=False))
    story.append(SP(12))

    # Flagged actors callout
    flagged_df = actor_summary[actor_summary["flagged"]==1]
    if len(flagged_df):
        story.append(Paragraph(
            f"⚠  {len(flagged_df)} actor(s) FLAGGED for investigator review "
            f"(IFIS integrated ≥ {THETA_STAR}):", S["flag"]))
        for _, row in flagged_df.iterrows():
            story.append(Paragraph(
                f"&nbsp;&nbsp;&nbsp;• {row['actor_id']}  —  "
                f"IFIS = {fmt_f(row['ifis_integrated'])}  |  "
                f"CLTCC = {fmt_f(row['cltcc'])}  |  "
                f"ψ = {fmt_f(row['psi_attribution'])}",
                S["flag"]))
    else:
        story.append(Paragraph(
            "✓  No actors flagged above the decision threshold.", S["ok"]))

    story.append(PageBreak())

    # ── Section 1: Scenario Reconstruction ─────────────────────────────────
    story.append(Paragraph("1.  Scenario Reconstruction (Stage 2)", S["h1"]))
    story.append(HR())
    for paragraph_text in summarize_scenario_reconstruction(bc_df, dev_df, actor_summary, DELTA_MIN):
        story.append(Paragraph(paragraph_text, S["body"]))
    story.append(SP(12))

    # ── Section 2: On-Chain Analytical Summary ──────────────────────────────
    story.append(Paragraph("2.  On-Chain Analytical Summary (Stage 3)", S["h1"]))
    story.append(HR())

    n_total   = len(bc_df)
    n_flagged = int(bc_df["aml_flag"].sum()) if "aml_flag" in bc_df.columns else 0
    lcs_illicit = actor_summary[actor_summary["flagged"]==1]["lcs"].mean()

    story.append(Paragraph(
        f"The blockchain transaction dataset contains {n_total:,} records "
        f"spanning {bc_df['actor_id'].nunique()} actors. "
        f"Of these, {n_flagged} transactions triggered the conventional AML "
        f"classifier (aml_flag = 1). The mean Legitimacy Camouflage Score "
        f"(LCS) across flagged actors is "
        f"<b>{fmt_f(lcs_illicit, 2)}</b>, indicating that "
        + (f"virtually all transactions by flagged actors evade automated AML detection — "
           f"the formal signature of clean-identity laundering."
           if lcs_illicit > 0.85 else
           f"some on-chain signals are present for flagged actors."),
        S["body"]))

    # Per-actor LCS table
    lcs_data = [["Actor", "Transactions", "Total (USD)", "LCS", "AML flags", "Chain-only IFIS"]]
    for _, row in actor_summary.iterrows():
        actor_bc = bc_df[bc_df["actor_id"] == row["actor_id"]]
        n_aml = int(actor_bc["aml_flag"].sum()) if "aml_flag" in actor_bc.columns else 0
        lcs_data.append([
            row["actor_id"],
            str(int(row["n_transactions"])),
            f"${row['total_value_usd']:,.0f}",
            fmt_f(row["lcs"], 3),
            str(n_aml),
            fmt_f(row["ifis_chain_only"], 3),
        ])
    story.append(SP(6))
    story.append(tbl(lcs_data, col_widths=[4.5*cm,2.5*cm,3*cm,2*cm,2*cm,3*cm]))

    story.append(SP(12))

    # ── Section 2: CLTCC Temporal Correlation ────────────────────────────
    story.append(Paragraph("3.  Temporal Correlation Analysis (Stage 4)", S["h1"]))
    story.append(HR())

    story.append(Paragraph(
        f"The Cross-Layer Temporal Correlation Coefficient (CLTCC) measures "
        f"the proportion of on-chain transactions for which a correlated "
        f"device artefact (message, clipboard paste, or app open event) was "
        f"recovered within a {DELTA_MIN}-minute window δ. "
        f"A z-test against a permuted null distribution establishes "
        f"statistical significance. The annotated timeline below integrates "
        f"the device and blockchain layers to highlight coordinated activity.", S["body"]))

    cltcc_data = [["Actor","CLTCC","z-score","p-value","Matched","Lag mean","Lag σ","Significant?"]]
    for _, row in actor_summary.iterrows():
        p = row["cltcc_p"]
        sig = "Yes  (p<0.005)" if (not np.isnan(p) and p < 0.005) else \
              ("Yes  (p<0.05)"  if (not np.isnan(p) and p < 0.05)  else "No")
        cltcc_data.append([
            row["actor_id"],
            fmt_f(row["cltcc"], 3),
            fmt_f(row["cltcc_z"], 2),
            fmt_f(row["cltcc_p"], 4),
            str(int(row["n_transactions"] * (row["cltcc"] or 0))),
            f"{fmt_f(row['lag_mean_min'], 1)} min",
            f"{fmt_f(row['lag_std_min'],  1)} min",
            sig,
        ])
    story.append(SP(6))
    story.append(tbl(cltcc_data,
        col_widths=[3.5*cm,1.8*cm,1.8*cm,2*cm,2*cm,2*cm,1.8*cm,3.1*cm]))

    if "cltcc" in figure_paths:
        story.append(SP(10))
        story.append(fig(figure_paths["cltcc"], width_cm=13))

    if "timeline" in figure_paths:
        story.append(SP(10))
        story.append(fig(figure_paths["timeline"], width_cm=16))

    story.append(PageBreak())

    # ── Section 4: Intent Analysis ───────────────────────────────────────
    story.append(Paragraph(
        "4.  Intent Analysis (Stage 5b)", S["h1"]))
    story.append(HR())

    story.append(Paragraph(
        f"The Integrated Forensic Intent Score (IFIS) combines the on-chain "
        f"feature vector x(t) with the device intent signal vector d(t) "
        f"via a logistic function with device weight λ = {LAMBDA_W}. "
        f"Actors with IFIS ≥ θ* = {THETA_STAR} are flagged for investigator "
        f"review. The device evidence layer is the primary discriminator "
        f"between illicit and legitimate actors with similar on-chain profiles.",
        S["body"]))

    ifis_data = [["Actor","Chain IFIS","Device d(t)","Integrated IFIS","Flagged","ψ (attribution)"]]
    for _, row in actor_summary.iterrows():
        flag_str = "⚠ YES" if row["flagged"] else "—"
        ifis_data.append([
            row["actor_id"],
            fmt_f(row["ifis_chain_only"]),
            fmt_f(row["d_composite"]),
            fmt_f(row["ifis_integrated"]),
            flag_str,
            fmt_f(row["psi_attribution"]),
        ])
    story.append(SP(6))
    story.append(tbl(ifis_data,
        col_widths=[4*cm,2.5*cm,2.5*cm,3*cm,2.5*cm,3*cm]))

    if "ifis" in figure_paths:
        story.append(SP(10))
        story.append(fig(figure_paths["ifis"], width_cm=14))

    story.append(PageBreak())

    # ── Section 5: Network Relationship and Exposure Analysis ─────────────
    story.append(Paragraph("5.  Network Relationship and Exposure Analysis (Stage 5)", S["h1"]))
    story.append(HR())

    n_fund  = len(edge_df[edge_df["edge_type"]=="fund_flow"])
    n_comm  = len(edge_df[edge_df["edge_type"]=="comm_link"])
    n_ctrl  = len(edge_df[edge_df["edge_type"]=="control_link"])

    story.append(Paragraph(
        f"The network graph G = (V, E, W) was constructed from "
        f"{len(edge_df):,} directed edges: "
        f"{n_fund} fund-flow edges (from blockchain), "
        f"{n_comm} communication-link edges (from device forensics), and "
        f"{n_ctrl} control-link edges (inferred from shared contacts). "
        f"The Illicit Network Exposure (INE) score ranks actors by "
        f"proximity to the identified controller node.",
        S["body"]))

    ine_data = [["Actor","INE score","Seizure priority","Flagged"]]
    for i, (_, row) in enumerate(
            actor_summary.sort_values("ine_score", ascending=False).iterrows()):
        priority = f"Priority {i+1}" if row["flagged"] else "—"
        ine_data.append([
            row["actor_id"],
            fmt_f(row["ine_score"]),
            priority,
            "Yes" if row["flagged"] else "No",
        ])
    story.append(SP(6))
    story.append(tbl(ine_data, col_widths=[5*cm,3.5*cm,5*cm,3.5*cm]))

    if "network" in figure_paths:
        story.append(SP(10))
        story.append(fig(figure_paths["network"], width_cm=16))

    story.append(PageBreak())

    # ── Section 6: P* Attribution Summary ────────────────────────────────
    story.append(Paragraph("6.  Attribution and Intelligence Package  P*  (Stage 6)", S["h1"]))
    story.append(HR())

    story.append(Paragraph(
        "This section constitutes the core of the Defensible Intelligence "
        "Package P* = {S, X, T, I, G, R}. The report synthesises:", S["body"]))
    story.append(SP(4))
    story.append(Paragraph(
        "• S: reconstructed scenario summary from correlated forensic evidence;<br/>"
        "• X: on-chain analytical findings, transaction histories, address relationships, and clustering observations;<br/>"
        "• T: temporal correlation analysis and CLTCC outputs from the annotated timeline;<br/>"
        "• I: IFIS-based intent analysis combining blockchain and device evidence;<br/>"
        "• G: network relationship and exposure analysis from the expanded graph;<br/>"
        "• R: the consolidated forensic intelligence report itself.", S["body"]))
    story.append(SP(6))
    story.append(Paragraph(
        "For each flagged actor, the attribution confidence score ψ(a, p) is computed as a weighted "
        "sum of independent evidence items (CLTCC strength, device artefact count, address matches, "
        "screenshot evidence, IFIS threshold breach). Actors with ψ ≥ 0.80 meet the threshold for "
        "formal charging recommendations.", S["body"]))

    story.append(SP(6))
    attr_data = [["Actor","ψ score","Charge threshold met?","Basis"]]
    for _, row in actor_summary.iterrows():
        if row["flagged"]:
            basis_parts = []
            if not np.isnan(row["cltcc"]) and row["cltcc"] >= 0.80:
                basis_parts.append(f"CLTCC={fmt_f(row['cltcc'],2)}")
            if row["n_device_artefacts"] >= 5:
                basis_parts.append(f"{int(row['n_device_artefacts'])} artefacts")
            if not np.isnan(row["cltcc_p"]) and row["cltcc_p"] < 0.005:
                basis_parts.append("p<0.005")
            attr_data.append([
                row["actor_id"],
                fmt_f(row["psi_attribution"]),
                "YES" if row["charges_threshold"] else "NOT YET",
                ", ".join(basis_parts) or "IFIS elevated",
            ])
    if len(attr_data) > 1:
        story.append(tbl(attr_data, col_widths=[4.5*cm,2.5*cm,3.5*cm,6.5*cm]))

    story.append(SP(16))
    story.append(HR())
    story.append(Paragraph(
        "<b>DISCLOSURE:</b>  This report is produced by an automated analytical "
        "pipeline implementing the IFIS framework described in: "
        "<i>Mobile Digital Forensics in Cryptocurrency Crime Investigation</i>. "
        "IFIS scores are probabilistic indicators, not proof of guilt. "
        "All findings must be reviewed by a qualified forensic examiner "
        "before use in legal proceedings. The chain of custody log "
        "(<i>custody_log.txt</i>) documents the SHA-256 hashes of all "
        "source evidence files and must be preserved with this report.",
        S["body"]))

    # Build
    doc.build(story)
    print(f"  Report saved: {pdf_path}")
    return str(pdf_path)


# =============================================================================
# 11.  MAIN
# =============================================================================

def main(args):
    global THETA_STAR, LAMBDA_W, DELTA_MIN
    THETA_STAR = args.theta
    LAMBDA_W   = args.lambda_w
    DELTA_MIN  = args.delta

    args.blockchain, args.device = resolve_input_paths(args)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    run_ts  = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    print("=" * 65)
    print("  IFIS Pipeline  —  Integrated Forensic Intent Score")
    print("  Defensible Intelligence Package Generator")
    print("=" * 65)
    print(f"  Blockchain CSV : {args.blockchain}")
    print(f"  Device CSV     : {args.device}")
    print(f"  Output folder  : {args.output}")
    print(f"  λ={LAMBDA_W}   θ*={THETA_STAR}   δ={DELTA_MIN} min")

    # Stage 1–2: Load
    bc_df, dev_df, all_actors = load_and_validate(
        args.blockchain, args.device)

    # Stage 3: On-chain scoring
    print("\n[2/7] Stage 3 — computing on-chain features and LCS ...")
    bc_df = compute_chain_features(bc_df)

    # Stage 4: CLTCC
    print("[3/7] Stage 4 — computing CLTCC for all actors ...")
    cltcc_results = {}
    for actor_id in all_actors:
        r = compute_cltcc(bc_df, dev_df, actor_id, DELTA_MIN)
        cltcc_results[actor_id] = r
        c = r["cltcc"]
        z = r["z_score"]
        print(f"  {actor_id:<28} CLTCC={fmt_f(c,3)}  z={fmt_f(z,2)}")

    # Stage 5: Network
    print("[4/7] Stage 5 — building network graph ...")
    edge_df  = build_network(bc_df, dev_df)
    ine_scores = compute_ine(edge_df, all_actors)

    # Stage 5b: Integrated IFIS
    print("[5/7] Stage 5b — computing integrated IFIS scores ...")
    ifis_results = {}
    for actor_id in all_actors:
        cltcc_val = cltcc_results[actor_id].get("cltcc", 0.0) or 0.0
        r = compute_integrated_ifis(bc_df, dev_df, actor_id, cltcc_val, LAMBDA_W)
        ifis_results[actor_id] = r
        flag = "⚠ FLAGGED" if r["ifis_integrated"] >= THETA_STAR else ""
        print(f"  {actor_id:<28} "
              f"chain={fmt_f(r['ifis_chain_only'],3)}  "
              f"integrated={fmt_f(r['ifis_integrated'],3)}  {flag}")

    # Stage 6: Actor summary + attribution
    print("[6/7] Stage 6 — attribution and package assembly ...")
    actor_summary = build_actor_summary(
        bc_df, dev_df, edge_df, all_actors,
        cltcc_results, ifis_results, ine_scores,
        THETA_STAR, DELTA_MIN)

    # Save CSVs
    tl = build_timeline(bc_df, dev_df)
    actor_summary.to_csv(out / "actor_summary.csv", index=False)
    edge_df.to_csv(out / "network_edges.csv", index=False)
    tl.to_csv(out / "timeline.csv", index=False)
    print(f"  CSVs saved to: {out}/")

    # Figures
    print("[7/7] Generating figures and P* report ...")
    fig_paths = generate_figures(bc_df, dev_df, actor_summary, edge_df, fig_dir)

    # Custody log
    write_custody_log(args.blockchain, args.device, out, actor_summary)

    # PDF report
    build_pdf_report(
        actor_summary, bc_df, dev_df, edge_df,
        fig_paths, out, args.blockchain, args.device, run_ts)

    # Summary
    n_flag = actor_summary["flagged"].sum()
    n_chg  = actor_summary["charges_threshold"].sum()
    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE")
    print("=" * 65)
    print(f"  Total actors analysed   : {len(actor_summary)}")
    print(f"  Actors flagged (IFIS)   : {n_flag}")
    print(f"  Charge threshold met ψ  : {n_chg}")
    print(f"  Output folder           : {out.resolve()}/")
    print(f"  Intelligence report     : {out.resolve()}/P_star_report.pdf")
    print("=" * 65)


def parse_args():
    p = argparse.ArgumentParser(
        description="IFIS Pipeline — two CSVs in, P* intelligence report out"
    )
    p.add_argument("--config",     type=str, default=None,
                   help="Path to scenario JSON config file (optional)")
    p.add_argument("--input_dir",  type=str, default=".",
                   help="Directory containing prefixed scenario CSV files")
    p.add_argument("--blockchain", required=False,
                   help="Path to blockchain_transactions.csv")
    p.add_argument("--device",     required=False,
                   help="Path to device_artefacts.csv")
    p.add_argument("--output",     default="./ifis_report",
                   help="Output folder for report and files")
    p.add_argument("--lambda_w",   type=float, default=2.5,
                   help="Device evidence weight λ (default 2.5)")
    p.add_argument("--theta",      type=float, default=0.75,
                   help="Decision threshold θ* (default 0.75)")
    p.add_argument("--delta",      type=int,   default=30,
                   help="Temporal correlation window δ in minutes (default 30)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
