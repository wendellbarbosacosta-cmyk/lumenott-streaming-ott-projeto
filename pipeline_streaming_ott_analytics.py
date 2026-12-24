"""LumenOTT Analytics — Streaming, Mídia Digital & OTT (SVOD + AVOD / Live).

Pipeline executivo de análise de dados (PEP 8) com NumPy/Pandas vetorizado,
Seaborn (300 DPI) e Plotly Dark interativo via CDN para auditoria de QoE,
Video Startup Time (VST / EBVS), monetização AVOD (Ad-Fill / SSAI), churn
30 dias e simulação financeira do Plano Streaming 4.0.

Referências de Mercado:
    - Conviva State of Streaming (Meta QoE Elite: Rebuffering <= 0,50%)
    - CTA-5004 QoE Standard (Meta Início Instantâneo: VST <= 2,0 s)
    - IAB Tech Lab SSAI / VAST (Meta Ad-Fill >= 88,0% e Churn 30d <= 4,5%)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import seaborn as sns  # noqa: E402

# ---------------------------------------------------------------------------
# Regras de Negócio e Constantes (Conviva / CTA-5004 / IAB Tech Lab)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "dataset_streaming_ott_lumenott.csv"
OUTPUT_DIR = BASE_DIR / "outputs_lumenott"

REBUFFER_ELITE_TARGET_PCT: float = 0.50
REBUFFER_CRITICAL_THRESHOLD_PCT: float = 1.50

VST_FAST_TARGET_SEC: float = 2.00
VST_CRITICAL_THRESHOLD_SEC: float = 4.50

AD_FILL_HEALTHY_TARGET_PCT: float = 88.0
AD_FILL_CRITICAL_THRESHOLD_PCT: float = 70.0

CHURN_HEALTHY_TARGET_PCT: float = 4.5
CHURN_CRITICAL_THRESHOLD_PCT: float = 9.0

DEFAULT_CAPEX_MULTI_CDN_BRL: float = 18_000_000.0
DEFAULT_CAPEX_SSAI_BRL: float = 11_500_000.0
DEFAULT_CAPEX_AV1_WARMUP_BRL: float = 9_500_000.0

TIER_REBUF_ELITE = "QoE Elite (<= 0,50%)"
TIER_REBUF_WARN = "Degradação Moderada (0,51%–1,50%)"
TIER_REBUF_CRIT = "Ruptura Crítica (> 1,50%)"

TIER_VST_FAST = "Início Instantâneo (<= 2,0s)"
TIER_VST_WARN = "Latência Elevada (2,1s–4,5s)"
TIER_VST_CRIT = "Abandono EBVS Crítico (> 4,5s)"

TIER_MON_HEALTHY = "Monetização Saudável (Ad-Fill >= 88%)"
TIER_MON_WARN = "Erosão Moderada (70%–87%)"
TIER_MON_CRIT = "Vazamento Severo (< 70% / Churn Alto)"

TRUE_TOKENS = frozenset({"sim", "s", "true", "1", "yes"})
FALSE_TOKENS = frozenset({"nao", "não", "n", "false", "0", "no"})

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "cohort_id",
    "month",
    "content_vertical",
    "device_platform",
    "has_multi_cdn_ssai",
    "monthly_active_users",
    "rebuffering_ratio_pct",
    "video_startup_time_sec",
    "ad_fill_rate_pct",
    "churn_30d_pct",
    "completion_rate_pct",
    "avg_bitrate_mbps",
    "svod_churn_loss_brl",
    "avod_ad_loss_brl",
    "cdn_egress_waste_brl",
    "total_annual_loss_brl",
    "avoidable_revenue_loss_brl",
    "rebuffer_tier",
    "vst_tier",
    "monetization_tier",
)


@dataclass(frozen=True)
class VerticalSpec:
    """Especificação de comportamento por vertical de conteúdo OTT."""

    name: str
    weight: float
    multi_cdn_prob: float
    severity_scale: float
    ad_load_factor: float
    users_min: int
    users_max: int


@dataclass(frozen=True)
class PlatformSpec:
    """Especificação técnica de QoE e bloqueio de anúncios por dispositivo."""

    name: str
    weight: float
    multi_cdn_bonus: float
    qoe_penalty: float
    ad_block_penalty: float


VERTICAL_SPECS: Tuple[VerticalSpec, ...] = (
    VerticalSpec(
        "Esportes Ao Vivo (Futebol & PPV 4K)",
        0.24,
        0.26,
        1.48,
        1.25,
        42_000,
        115_000,
    ),
    VerticalSpec(
        "Séries Originais & Estreias SVOD",
        0.22,
        0.36,
        1.22,
        0.85,
        36_000,
        92_000,
    ),
    VerticalSpec(
        "Jornalismo Ao Vivo & Canais FAST (AVOD)",
        0.20,
        0.42,
        1.05,
        1.55,
        28_000,
        78_000,
    ),
    VerticalSpec(
        "Filmes Catálogo & Cinema On-Demand",
        0.18,
        0.52,
        0.88,
        0.95,
        22_000,
        64_000,
    ),
    VerticalSpec(
        "Infantil, Animes & Documentários (Benchmark)",
        0.16,
        0.80,
        0.52,
        0.72,
        18_000,
        52_000,
    ),
)

PLATFORM_SPECS: Tuple[PlatformSpec, ...] = (
    PlatformSpec(
        "Smart TVs Legadas (Tizen/WebOS 2018–2021)",
        0.24,
        -0.18,
        1.38,
        0.92,
    ),
    PlatformSpec(
        "Web Desktop & Mobile Browser (CSAI)", 0.23, -0.10, 1.15, 1.42
    ),
    PlatformSpec("Set-Top Boxes & Dongles Android TV", 0.20, 0.02, 1.02, 0.98),
    PlatformSpec("Apps Mobile Nativos (iOS & Android)", 0.18, 0.12, 0.86, 0.82),
    PlatformSpec(
        "Apple TV 4K & Smart TVs Modernas (Benchmark)",
        0.15,
        0.28,
        0.65,
        0.62,
    ),
)


def parse_bool_flag(series: pd.Series) -> np.ndarray:
    """Converte com segurança flags Sim/Não, 0/1 ou bool para ndarray bool."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series.dtype):
        return series.to_numpy(dtype=float) != 0

    normalized = series.astype(str).str.strip().str.lower()
    invalid = sorted(set(normalized.unique()) - TRUE_TOKENS - FALSE_TOKENS)
    if invalid:
        bad = ", ".join(invalid)
        raise ValueError(f"Valores booleanos inválidos em flag: {bad}")
    return normalized.isin(TRUE_TOKENS).to_numpy(dtype=bool)


def classify_rebuffer_tier(rebuffer_pct: float) -> str:
    """Regra 1 (Conviva): Classifica severidade de Rebuffering Ratio."""
    if rebuffer_pct <= REBUFFER_ELITE_TARGET_PCT:
        return TIER_REBUF_ELITE
    if rebuffer_pct <= REBUFFER_CRITICAL_THRESHOLD_PCT:
        return TIER_REBUF_WARN
    return TIER_REBUF_CRIT


def classify_vst_tier(vst_sec: float) -> str:
    """Regra 2 (CTA-5004): Classifica Video Startup Time e risco de EBVS."""
    if vst_sec <= VST_FAST_TARGET_SEC:
        return TIER_VST_FAST
    if vst_sec <= VST_CRITICAL_THRESHOLD_SEC:
        return TIER_VST_WARN
    return TIER_VST_CRIT


def classify_monetization_tier(
    ad_fill_pct: float, churn_30d_pct: float
) -> str:
    """Regra 3 (IAB SSAI): Classifica saúde de monetização AVOD e retenção."""
    if (
        ad_fill_pct < AD_FILL_CRITICAL_THRESHOLD_PCT
        or churn_30d_pct > CHURN_CRITICAL_THRESHOLD_PCT
    ):
        return TIER_MON_CRIT
    if (
        ad_fill_pct >= AD_FILL_HEALTHY_TARGET_PCT
        and churn_30d_pct <= CHURN_HEALTHY_TARGET_PCT
    ):
        return TIER_MON_HEALTHY
    return TIER_MON_WARN


def classify_rebuffer_tiers(values: pd.Series | np.ndarray) -> np.ndarray:
    """Classificador vetorizado de Rebuffering Ratio (Conviva)."""
    arr = np.asarray(values, dtype=float)
    return np.select(
        [
            arr <= REBUFFER_ELITE_TARGET_PCT,
            arr <= REBUFFER_CRITICAL_THRESHOLD_PCT,
        ],
        [TIER_REBUF_ELITE, TIER_REBUF_WARN],
        default=TIER_REBUF_CRIT,
    )


def classify_vst_tiers(values: pd.Series | np.ndarray) -> np.ndarray:
    """Classificador vetorizado de Video Startup Time (CTA-5004)."""
    arr = np.asarray(values, dtype=float)
    return np.select(
        [arr <= VST_FAST_TARGET_SEC, arr <= VST_CRITICAL_THRESHOLD_SEC],
        [TIER_VST_FAST, TIER_VST_WARN],
        default=TIER_VST_CRIT,
    )


def classify_monetization_tiers(
    ad_fill: pd.Series | np.ndarray, churn_30d: pd.Series | np.ndarray
) -> np.ndarray:
    """Classificador vetorizado de saúde AVOD e churn 30d (IAB SSAI)."""
    ad_arr = np.asarray(ad_fill, dtype=float)
    ch_arr = np.asarray(churn_30d, dtype=float)
    return np.select(
        [
            (ad_arr < AD_FILL_CRITICAL_THRESHOLD_PCT)
            | (ch_arr > CHURN_CRITICAL_THRESHOLD_PCT),
            (ad_arr >= AD_FILL_HEALTHY_TARGET_PCT)
            & (ch_arr <= CHURN_HEALTHY_TARGET_PCT),
        ],
        [TIER_MON_CRIT, TIER_MON_HEALTHY],
        default=TIER_MON_WARN,
    )


def _validate_schema(df: pd.DataFrame) -> None:
    """Valida presença das 20 colunas canônicas do schema LumenOTT."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        cols_str = ", ".join(missing)
        raise ValueError(f"Colunas obrigatórias ausentes: {cols_str}")


def build_streaming_dataset(
    n_cohorts: int = 500, seed: int = 42
) -> pd.DataFrame:
    """Gera base determinística 100% vetorizada no schema de 20 colunas."""
    rng = np.random.default_rng(seed)

    v_names = np.array([v.name for v in VERTICAL_SPECS], dtype=object)
    v_weights = np.array([v.weight for v in VERTICAL_SPECS], dtype=float)
    v_mc_prob = np.array(
        [v.multi_cdn_prob for v in VERTICAL_SPECS], dtype=float
    )
    v_sev = np.array([v.severity_scale for v in VERTICAL_SPECS], dtype=float)
    v_ad = np.array([v.ad_load_factor for v in VERTICAL_SPECS], dtype=float)
    v_umin = np.array([v.users_min for v in VERTICAL_SPECS], dtype=np.int64)
    v_umax = np.array([v.users_max for v in VERTICAL_SPECS], dtype=np.int64)

    p_names = np.array([p.name for p in PLATFORM_SPECS], dtype=object)
    p_weights = np.array([p.weight for p in PLATFORM_SPECS], dtype=float)
    p_mc_bonus = np.array(
        [p.multi_cdn_bonus for p in PLATFORM_SPECS], dtype=float
    )
    p_qoe = np.array([p.qoe_penalty for p in PLATFORM_SPECS], dtype=float)
    p_adblk = np.array(
        [p.ad_block_penalty for p in PLATFORM_SPECS], dtype=float
    )

    v_idx = rng.choice(len(VERTICAL_SPECS), size=n_cohorts, p=v_weights)
    p_idx = rng.choice(len(PLATFORM_SPECS), size=n_cohorts, p=p_weights)

    mc_prob = np.clip(v_mc_prob[v_idx] + p_mc_bonus[p_idx], 0.12, 0.92)
    has_mc = rng.random(n_cohorts) < mc_prob
    mau = rng.integers(v_umin[v_idx], v_umax[v_idx] + 1)

    raw_rebuf_leg = (
        (1.45 + rng.random(n_cohorts) * 2.35)
        * (0.76 + 0.24 * v_sev[v_idx])
        * (0.78 + 0.22 * p_qoe[p_idx])
    )
    rebuffer_pct = np.round(
        np.where(
            has_mc,
            0.18 + rng.random(n_cohorts) * 0.36,
            np.clip(raw_rebuf_leg, 1.25, 4.85),
        ),
        2,
    )

    raw_vst_leg = (3.6 + rng.random(n_cohorts) * 3.4) * (
        0.82 + 0.18 * p_qoe[p_idx]
    )
    vst_sec = np.round(
        np.where(
            has_mc,
            0.95 + rng.random(n_cohorts) * 1.15,
            np.clip(raw_vst_leg, 3.10, 8.40),
        ),
        2,
    )

    ad_pen = np.where(v_ad[v_idx] > 1.2, 4.2, 0.0)
    raw_ad_leg = (
        76.5
        - rng.random(n_cohorts) * 22.5 * (0.7 + 0.3 * p_adblk[p_idx])
        - ad_pen
    )
    ad_fill_pct = np.round(
        np.where(
            has_mc,
            88.5 + rng.random(n_cohorts) * 8.5,
            np.clip(raw_ad_leg, 44.0, 79.0),
        ),
        1,
    )

    rebuf_churn_pen = np.where(rebuffer_pct > 2.4, 1.8, 0.0)
    raw_churn_leg = (
        7.8
        + rng.random(n_cohorts) * 5.8 * (0.75 + 0.25 * v_sev[v_idx])
        + rebuf_churn_pen
    )
    churn_30d_pct = np.round(
        np.where(
            has_mc,
            2.2 + rng.random(n_cohorts) * 2.1,
            np.minimum(16.8, raw_churn_leg),
        ),
        2,
    )

    completion_pct = np.round(
        np.where(
            has_mc,
            74.0 + rng.random(n_cohorts) * 18.0,
            np.maximum(
                32.0, 62.0 - rebuffer_pct * 6.5 - rng.random(n_cohorts) * 8.0
            ),
        ),
        1,
    )
    bitrate_mbps = np.round(
        np.where(
            has_mc,
            6.8 + rng.random(n_cohorts) * 4.4,
            2.8 + rng.random(n_cohorts) * 2.6,
        ),
        2,
    )

    user_factor = mau / 50_000.0
    rebuf_mult = np.where(
        rebuffer_pct > REBUFFER_CRITICAL_THRESHOLD_PCT, 1.42, 1.0
    )
    ebvs_mult = np.where(vst_sec > VST_CRITICAL_THRESHOLD_SEC, 1.28, 1.0)

    svod_loss = np.round(
        np.where(
            has_mc,
            (14_000 + rng.random(n_cohorts) * 26_000)
            * user_factor
            * v_sev[v_idx],
            (460_000 + rng.random(n_cohorts) * 440_000)
            * user_factor
            * v_sev[v_idx]
            * p_qoe[p_idx]
            * rebuf_mult,
        )
    )
    avod_loss = np.round(
        np.where(
            has_mc,
            (9_000 + rng.random(n_cohorts) * 18_000)
            * user_factor
            * v_ad[v_idx],
            (290_000 + rng.random(n_cohorts) * 310_000)
            * user_factor
            * v_ad[v_idx]
            * p_adblk[p_idx]
            * ebvs_mult,
        )
    )
    cdn_waste = np.round(
        np.where(
            has_mc,
            (6_000 + rng.random(n_cohorts) * 14_000) * user_factor,
            (145_000 + rng.random(n_cohorts) * 175_000)
            * user_factor
            * (0.8 + 0.2 * v_sev[v_idx]),
        )
    )

    total_loss = svod_loss + avod_loss + cdn_waste
    is_compliant = (
        has_mc
        & (rebuffer_pct <= REBUFFER_ELITE_TARGET_PCT)
        & (vst_sec <= VST_FAST_TARGET_SEC)
        & (ad_fill_pct >= AD_FILL_HEALTHY_TARGET_PCT)
    )
    avoidable_loss = np.where(
        is_compliant,
        0.0,
        np.round(total_loss * np.where(has_mc, 0.48, 0.89)),
    )

    months = [f"2025-{(i % 12) + 1:02d}" for i in range(n_cohorts)]
    cohort_ids = [f"LMN-{8001 + i}" for i in range(n_cohorts)]
    return pd.DataFrame(
        {
            "cohort_id": cohort_ids,
            "month": months,
            "content_vertical": v_names[v_idx],
            "device_platform": p_names[p_idx],
            "has_multi_cdn_ssai": np.where(has_mc, "Sim", "Nao"),
            "monthly_active_users": mau,
            "rebuffering_ratio_pct": rebuffer_pct,
            "video_startup_time_sec": vst_sec,
            "ad_fill_rate_pct": ad_fill_pct,
            "churn_30d_pct": churn_30d_pct,
            "completion_rate_pct": completion_pct,
            "avg_bitrate_mbps": bitrate_mbps,
            "svod_churn_loss_brl": svod_loss,
            "avod_ad_loss_brl": avod_loss,
            "cdn_egress_waste_brl": cdn_waste,
            "total_annual_loss_brl": total_loss,
            "avoidable_revenue_loss_brl": avoidable_loss,
            "rebuffer_tier": classify_rebuffer_tiers(rebuffer_pct),
            "vst_tier": classify_vst_tiers(vst_sec),
            "monetization_tier": classify_monetization_tiers(
                ad_fill_pct, churn_30d_pct
            ),
        }
    )


def load_or_generate_dataset(
    csv_path: Path = DEFAULT_DATASET_PATH,
    n_cohorts: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Carrega o CSV calibrado sem sobrescrevê-lo, ou gera base sintética."""
    path = Path(csv_path)
    if path.exists():
        df = pd.read_csv(path)
        _validate_schema(df)
        return df
    return build_streaming_dataset(n_cohorts=n_cohorts, seed=seed)


def analyze_business_questions(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Executa agregações executivas para Baseline, Q1 (Pareto) e Q2."""
    _validate_schema(df)
    mc_bool = parse_bool_flag(df["has_multi_cdn_ssai"])
    tmp = df.copy()
    tmp["_has_mc"] = mc_bool.astype(float)

    total_avoidable = float(df["avoidable_revenue_loss_brl"].sum())
    total_loss = float(df["total_annual_loss_brl"].sum())

    by_vertical = (
        tmp.groupby("content_vertical", as_index=False)
        .agg(
            cohorts=("cohort_id", "count"),
            total_mau=("monthly_active_users", "sum"),
            avg_rebuffer_pct=("rebuffering_ratio_pct", "mean"),
            avg_vst_sec=("video_startup_time_sec", "mean"),
            avg_ad_fill_pct=("ad_fill_rate_pct", "mean"),
            avg_churn_30d_pct=("churn_30d_pct", "mean"),
            multi_cdn_pct=("_has_mc", lambda s: float(s.mean() * 100.0)),
            avoidable_loss_brl=("avoidable_revenue_loss_brl", "sum"),
        )
        .sort_values("avoidable_loss_brl", ascending=False)
        .reset_index(drop=True)
    )
    by_vertical["share_pct"] = (
        by_vertical["avoidable_loss_brl"] / total_avoidable * 100.0
    )

    by_platform = (
        tmp.groupby("device_platform", as_index=False)
        .agg(
            cohorts=("cohort_id", "count"),
            avg_rebuffer_pct=("rebuffering_ratio_pct", "mean"),
            avg_vst_sec=("video_startup_time_sec", "mean"),
            avg_ad_fill_pct=("ad_fill_rate_pct", "mean"),
            multi_cdn_pct=("_has_mc", lambda s: float(s.mean() * 100.0)),
            avoidable_loss_brl=("avoidable_revenue_loss_brl", "sum"),
        )
        .sort_values("avoidable_loss_brl", ascending=False)
        .reset_index(drop=True)
    )
    by_platform["share_pct"] = (
        by_platform["avoidable_loss_brl"] / total_avoidable * 100.0
    )

    modern_df = df[mc_bool]
    legacy_df = df[~mc_bool]
    crit_qoe_df = df[
        df["rebuffering_ratio_pct"] > REBUFFER_CRITICAL_THRESHOLD_PCT
    ]
    elite_qoe_df = df[
        df["rebuffering_ratio_pct"] <= REBUFFER_ELITE_TARGET_PCT
    ]

    metrics: Dict[str, Any] = {
        "n_cohorts": int(len(df)),
        "total_mau": int(df["monthly_active_users"].sum()),
        "avg_rebuffer_pct": round(float(df["rebuffering_ratio_pct"].mean()), 2),
        "avg_vst_sec": round(float(df["video_startup_time_sec"].mean()), 2),
        "avg_ad_fill_pct": round(float(df["ad_fill_rate_pct"].mean()), 1),
        "avg_churn_30d_pct": round(float(df["churn_30d_pct"].mean()), 2),
        "multi_cdn_count": int(mc_bool.sum()),
        "multi_cdn_pct": round(float(mc_bool.mean() * 100.0), 1),
        "critical_rebuffer_count": int(len(crit_qoe_df)),
        "critical_vst_count": int(
            (df["video_startup_time_sec"] > VST_CRITICAL_THRESHOLD_SEC).sum()
        ),
        "svod_churn_loss_brl": round(float(df["svod_churn_loss_brl"].sum())),
        "avod_ad_loss_brl": round(float(df["avod_ad_loss_brl"].sum())),
        "cdn_egress_waste_brl": round(float(df["cdn_egress_waste_brl"].sum())),
        "total_annual_loss_brl": round(total_loss),
        "total_avoidable_loss_brl": round(total_avoidable),
        "avoidable_pct": round((total_avoidable / total_loss) * 100.0, 1),
        "top2_verticals_share_pct": round(
            float(by_vertical.head(2)["share_pct"].sum()), 1
        ),
        "top2_verticals_loss_brl": round(
            float(by_vertical.head(2)["avoidable_loss_brl"].sum())
        ),
        "top2_platforms_share_pct": round(
            float(by_platform.head(2)["share_pct"].sum()), 1
        ),
        "top2_platforms_loss_brl": round(
            float(by_platform.head(2)["avoidable_loss_brl"].sum())
        ),
        "modern_rebuffer_pct": round(
            float(modern_df["rebuffering_ratio_pct"].mean()), 2
        ),
        "legacy_rebuffer_pct": round(
            float(legacy_df["rebuffering_ratio_pct"].mean()), 2
        ),
        "rebuffer_speedup_factor": round(
            float(
                legacy_df["rebuffering_ratio_pct"].mean()
                / modern_df["rebuffering_ratio_pct"].mean()
            ),
            1,
        ),
        "vst_speedup_factor": round(
            float(
                legacy_df["video_startup_time_sec"].mean()
                / modern_df["video_startup_time_sec"].mean()
            ),
            1,
        ),
        "churn_reduction_factor": round(
            float(
                legacy_df["churn_30d_pct"].mean()
                / modern_df["churn_30d_pct"].mean()
            ),
            1,
        ),
        "legacy_loss_multiplier": round(
            float(
                legacy_df["total_annual_loss_brl"].mean()
                / modern_df["total_annual_loss_brl"].mean()
            ),
            1,
        ),
        "critical_qoe_loss_multiplier": round(
            float(
                crit_qoe_df["total_annual_loss_brl"].mean()
                / elite_qoe_df["total_annual_loss_brl"].mean()
            ),
            1,
        ),
    }
    return by_vertical, by_platform, metrics


def simulate_streaming_4_0(
    df: pd.DataFrame,
    capex_multi_cdn: float = DEFAULT_CAPEX_MULTI_CDN_BRL,
    capex_ssai: float = DEFAULT_CAPEX_SSAI_BRL,
    capex_av1_warmup: float = DEFAULT_CAPEX_AV1_WARMUP_BRL,
) -> Dict[str, Any]:
    """Q3: Simulação vetorizada de 12 meses do Plano Streaming 4.0."""
    _validate_schema(df)

    mc_bool = parse_bool_flag(df["has_multi_cdn_ssai"])
    rebuf = df["rebuffering_ratio_pct"].to_numpy(dtype=float).copy()
    vst = df["video_startup_time_sec"].to_numpy(dtype=float).copy()
    ad_fill = df["ad_fill_rate_pct"].to_numpy(dtype=float).copy()
    churn = df["churn_30d_pct"].to_numpy(dtype=float).copy()

    svod = df["svod_churn_loss_brl"].to_numpy(dtype=float).copy()
    avod = df["avod_ad_loss_brl"].to_numpy(dtype=float).copy()
    cdn = df["cdn_egress_waste_brl"].to_numpy(dtype=float).copy()
    vert = df["content_vertical"].to_numpy()
    base_tot = df["total_annual_loss_brl"].to_numpy(dtype=float)
    base_av = df["avoidable_revenue_loss_brl"].to_numpy(dtype=float)

    # Alavanca 1: Multi-CDN + Edge ABR
    m1 = (~mc_bool) | (rebuf > REBUFFER_ELITE_TARGET_PCT)
    rebuf = np.where(
        m1, np.maximum(0.24, rebuf - np.maximum(0.0, rebuf - 0.32) * 0.78), rebuf
    )
    vst = np.where(
        m1, np.maximum(1.20, vst - np.maximum(0.0, vst - 1.55) * 0.56), vst
    )
    churn = np.where(
        m1, np.maximum(2.60, churn - np.maximum(0.0, churn - 3.60) * 0.58), churn
    )
    svod = np.where(m1, svod * 0.36, svod)
    cdn = np.where(m1, cdn * 0.44, cdn)

    # Alavanca 2: SSAI + Header Bidding
    m2 = (ad_fill < AD_FILL_HEALTHY_TARGET_PCT) | (~mc_bool)
    ad_fill = np.where(
        m2,
        np.minimum(96.5, ad_fill + np.maximum(0.0, 94.5 - ad_fill) * 0.84),
        ad_fill,
    )
    vst = np.where(
        m2, np.maximum(1.15, vst - np.maximum(0.0, vst - 1.45) * 0.38), vst
    )
    avod = np.where(m2, avod * 0.22, avod)
    svod = np.where(m2, svod * 0.84, svod)

    # Alavanca 3: Per-Title AV1 + Live Warmup (usa rebuf/vst atualizados)
    is_top_vert = np.isin(
        vert,
        [
            "Esportes Ao Vivo (Futebol & PPV 4K)",
            "Séries Originais & Estreias SVOD",
        ],
    )
    m3 = (
        (rebuf > REBUFFER_ELITE_TARGET_PCT)
        | (vst > VST_FAST_TARGET_SEC)
        | is_top_vert
    )
    rebuf = np.where(
        m3, np.maximum(0.22, rebuf - np.maximum(0.0, rebuf - 0.28) * 0.62), rebuf
    )
    vst = np.where(
        m3, np.maximum(1.10, vst - np.maximum(0.0, vst - 1.35) * 0.52), vst
    )
    churn = np.where(
        m3, np.maximum(2.40, churn - np.maximum(0.0, churn - 3.20) * 0.46), churn
    )
    svod = np.where(m3, svod * 0.48, svod)
    avod = np.where(m3, avod * 0.78, avod)
    cdn = np.where(m3, cdn * 0.35, cdn)

    proj_total = svod + avod + cdn
    safe_tot = np.where(base_tot > 0, base_tot, 1.0)
    residual = np.where(
        base_tot > 0, np.minimum(base_av, base_av * (proj_total / safe_tot)), 0.0
    )

    total_capex = capex_multi_cdn + capex_ssai + capex_av1_warmup
    baseline_avoidable = float(base_av.sum())
    gross_savings = max(0.0, baseline_avoidable - float(residual.sum()))
    net_gain = gross_savings - total_capex

    return {
        "impacted_cohorts": int((m1 | m2 | m3).sum()),
        "projected_rebuffer_pct": round(float(rebuf.mean()), 2),
        "projected_vst_sec": round(float(vst.mean()), 2),
        "projected_ad_fill_pct": round(float(ad_fill.mean()), 1),
        "projected_churn_30d_pct": round(float(churn.mean()), 2),
        "projected_critical_qoe_count": int(
            (rebuf > REBUFFER_CRITICAL_THRESHOLD_PCT).sum()
        ),
        "total_capex_brl": round(total_capex),
        "gross_savings_brl": round(gross_savings),
        "net_gain_brl": round(net_gain),
        "roi_multiple": round(
            gross_savings / total_capex if total_capex > 0 else 0.0, 2
        ),
        "payback_months": round(
            (total_capex / gross_savings * 12.0) if gross_savings > 0 else 0.0,
            1,
        ),
    }


def export_executive_visuals(
    df: pd.DataFrame,
    by_vertical: pd.DataFrame,
    by_platform: pd.DataFrame,
    sim: Dict[str, Any],
    output_dir: Path = OUTPUT_DIR,
) -> Tuple[Path, Path, Path]:
    """Gera gráfico PNG (300 DPI) e 2 HTMLs interativos Plotly Dark CDN."""
    _validate_schema(df)
    _ = by_platform
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # --- Q1: Pareto por Vertical (Seaborn 300 DPI) ---
    plot_df = by_vertical.copy().reset_index(drop=True)
    plot_df["avoidable_m"] = plot_df["avoidable_loss_brl"] / 1e6
    top2_share = float(plot_df["share_pct"].iloc[:2].sum())
    top2_m = float(plot_df["avoidable_loss_brl"].iloc[:2].sum() / 1e6)

    q1_path = out / "q1_pareto_verticais_ott.png"
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=plot_df,
        y="content_vertical",
        x="avoidable_m",
        hue="content_vertical",
        legend=False,
        palette="magma",
        ax=ax,
    )
    max_val = float(plot_df["avoidable_m"].max())
    ax.set_xlim(0, max_val * 1.28)
    for idx, row in plot_df.iterrows():
        ax.text(
            row["avoidable_m"] + max_val * 0.015,
            idx,
            f"R$ {row['avoidable_m']:.1f}M ({row['share_pct']:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_title(
        "LumenOTT (Q1) — Perda Evitável Anual por Vertical de Conteúdo "
        "(R$ Milhões)",
        fontsize=13,
        fontweight="bold",
        pad=24,
    )
    ax.text(
        0.5,
        1.02,
        f"Pareto: Top 2 verticais concentram {top2_share:.1f}% "
        f"(R$ {top2_m:.1f}M) da perda evitável anual",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#475569",
    )
    ax.set_xlabel("Perda Evitável Anual (R$ Milhões)", fontsize=11)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=10)
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    fig.savefig(q1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Q2: Mapa Interativo QoE (Plotly Dark + CDN) ---
    scatter_df = df.copy()
    scatter_df["arquitetura"] = np.where(
        parse_bool_flag(scatter_df["has_multi_cdn_ssai"]),
        "Multi-CDN + Edge ABR + SSAI",
        "Single-CDN + CSAI (Legado)",
    )
    q2_path = out / "q2_mapa_qoe_rebuffer_vst.html"
    fig_scatter = px.scatter(
        scatter_df,
        x="rebuffering_ratio_pct",
        y="video_startup_time_sec",
        color="arquitetura",
        size="avoidable_revenue_loss_brl",
        hover_name="cohort_id",
        hover_data={
            "content_vertical": True,
            "device_platform": True,
            "ad_fill_rate_pct": ":.1f",
            "churn_30d_pct": ":.2f",
            "avoidable_revenue_loss_brl": ":,.0f",
        },
        color_discrete_map={
            "Multi-CDN + Edge ABR + SSAI": "#e879f9",
            "Single-CDN + CSAI (Legado)": "#fb7185",
        },
        title="LumenOTT (Q2) — Mapa de Risco QoE: Rebuffering (%) vs VST (s)",
        labels={
            "rebuffering_ratio_pct": "Rebuffering Ratio (%)",
            "video_startup_time_sec": "Video Startup Time — VST (s)",
            "arquitetura": "Arquitetura OTT",
            "avoidable_revenue_loss_brl": "Perda Evitável (R$)",
        },
        template="plotly_dark",
    )
    fig_scatter.add_vline(
        x=REBUFFER_ELITE_TARGET_PCT,
        line_dash="dash",
        line_color="#34d399",
        annotation_text="Elite <= 0,50%",
        annotation_position="top left",
    )
    fig_scatter.add_vline(
        x=REBUFFER_CRITICAL_THRESHOLD_PCT,
        line_dash="dash",
        line_color="#fbbf24",
        annotation_text="Crítico > 1,50%",
        annotation_position="top right",
    )
    fig_scatter.add_hline(
        y=VST_FAST_TARGET_SEC,
        line_dash="dash",
        line_color="#34d399",
        annotation_text="Meta VST <= 2,00 s",
        annotation_position="bottom right",
    )
    fig_scatter.update_layout(
        margin={"l": 60, "r": 40, "t": 70, "b": 60},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0.0},
    )
    fig_scatter.write_html(str(q2_path), include_plotlyjs="cdn")

    # --- Q3: Waterfall Business Case 12M (Plotly Dark + CDN) ---
    q3_path = out / "q3_waterfall_streaming_4_0.html"
    fig_waterfall = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["relative", "relative", "total"],
            x=[
                "Economia Bruta Streaming 4.0",
                "CAPEX Anual (Multi-CDN + SSAI + AV1)",
                "Ganho Líquido 12 Meses",
            ],
            y=[
                sim["gross_savings_brl"] / 1e6,
                -sim["total_capex_brl"] / 1e6,
                sim["net_gain_brl"] / 1e6,
            ],
            texttemplate="R$ %{y:.1f}M",
            increasing={"marker": {"color": "#10b981"}},
            decreasing={"marker": {"color": "#f43f5e"}},
            totals={"marker": {"color": "#d946ef"}},
        )
    )
    fig_waterfall.update_layout(
        title=(
            "LumenOTT (Q3) — Business Case 12 Meses do Plano Streaming 4.0 "
            f"(ROI {sim['roi_multiple']:.2f}x | Payback "
            f"{sim['payback_months']:.1f}m)"
        ),
        yaxis_title="R$ Milhões",
        template="plotly_dark",
        margin={"l": 60, "r": 40, "t": 70, "b": 60},
    )
    fig_waterfall.write_html(str(q3_path), include_plotlyjs="cdn")

    return q1_path, q2_path, q3_path


def _configure_stdout_utf8() -> None:
    """Garante saída UTF-8 segura em consoles Windows."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")


def main(
    csv_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Executa o pipeline completo LumenOTT preservando o CSV calibrado."""
    _configure_stdout_utf8()

    df = load_or_generate_dataset(csv_path=csv_path)
    by_vertical, by_platform, metrics = analyze_business_questions(df)
    sim = simulate_streaming_4_0(df)
    artifacts = export_executive_visuals(
        df, by_vertical, by_platform, sim, output_dir=output_dir
    )

    print("=" * 80)
    print(
        "LUMENOTT ANALYTICS — STREAMING, QoE (CONVIVA), AVOD & CHURN OTT"
    )
    print("=" * 80)
    print(
        f"Coortes Auditadas:    {metrics['n_cohorts']} | "
        f"MAU: {metrics['total_mau'] / 1e6:.2f}M | "
        f"Multi-CDN/SSAI: {metrics['multi_cdn_count']}/{metrics['n_cohorts']} "
        f"({metrics['multi_cdn_pct']:.1f}%)"
    )
    print(
        f"Perda Total / Evit.:  R$ {metrics['total_annual_loss_brl'] / 1e6:.2f}M"
        f" / R$ {metrics['total_avoidable_loss_brl'] / 1e6:.2f}M "
        f"({metrics['avoidable_pct']:.1f}%)"
    )
    print(
        f"QoE Baseline:         Rebuf {metrics['avg_rebuffer_pct']:.2f}% | "
        f"VST {metrics['avg_vst_sec']:.2f}s | "
        f"Ad-Fill {metrics['avg_ad_fill_pct']:.1f}% | "
        f"Churn {metrics['avg_churn_30d_pct']:.2f}%"
    )
    print("-" * 80)
    print(
        f"Q1 Top 2 Verticais:   {metrics['top2_verticals_share_pct']:.1f}% "
        f"(R$ {metrics['top2_verticals_loss_brl'] / 1e6:.2f}M)"
    )
    print(
        f"Q1 Top 2 Plataformas: {metrics['top2_platforms_share_pct']:.1f}% "
        f"(R$ {metrics['top2_platforms_loss_brl'] / 1e6:.2f}M)"
    )
    print(
        f"Q2 Multi-CDN vs Leg.: Rebuf {metrics['rebuffer_speedup_factor']:.1f}x"
        f" | VST {metrics['vst_speedup_factor']:.1f}x | "
        f"Churn {metrics['churn_reduction_factor']:.1f}x | "
        f"Perda {metrics['legacy_loss_multiplier']:.1f}x menor"
    )
    print(
        f"Q2 Ruptura > 1,50%:   Perda "
        f"{metrics['critical_qoe_loss_multiplier']:.1f}x maior vs QoE Elite"
    )
    print("-" * 80)
    print(
        f"Q3 Streaming 4.0 ({sim['impacted_cohorts']} coortes | "
        f"CAPEX R$ {sim['total_capex_brl'] / 1e6:.2f}M):"
    )
    print(
        f"   Rebuf {sim['projected_rebuffer_pct']:.2f}% | "
        f"VST {sim['projected_vst_sec']:.2f}s | "
        f"Ad-Fill {sim['projected_ad_fill_pct']:.1f}% | "
        f"Churn {sim['projected_churn_30d_pct']:.2f}% | "
        f"Críticos >1,5%: {sim['projected_critical_qoe_count']}"
    )
    print(
        f"   Economia R$ {sim['gross_savings_brl'] / 1e6:.2f}M | "
        f"Líquido R$ {sim['net_gain_brl'] / 1e6:.2f}M | "
        f"ROI {sim['roi_multiple']:.2f}x | Payback {sim['payback_months']:.1f}m"
    )
    print("-" * 80)
    print(
        "Artefatos: " + " | ".join(path.name for path in artifacts)
    )
    print("=" * 80)

    return {"metrics": metrics, "sim": sim, "artifacts": artifacts}


if __name__ == "__main__":
    main()
