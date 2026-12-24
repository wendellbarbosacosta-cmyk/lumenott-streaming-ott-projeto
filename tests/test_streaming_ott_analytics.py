"""Testes unitários e de integridade analítica do LumenOTT Analytics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline_streaming_ott_analytics import (
    DEFAULT_DATASET_PATH,
    REQUIRED_COLUMNS,
    analyze_business_questions,
    build_streaming_dataset,
    classify_monetization_tiers,
    classify_rebuffer_tiers,
    classify_vst_tiers,
    export_executive_visuals,
    load_or_generate_dataset,
    parse_bool_flag,
    simulate_streaming_4_0,
)


@pytest.fixture(scope="module")
def calibrated_df() -> pd.DataFrame:
    """Carrega uma única vez a base calibrada de 500 coortes OTT."""
    return load_or_generate_dataset(DEFAULT_DATASET_PATH)


def test_load_calibrated_csv_schema_and_integrity(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida contagem, schema de 20 colunas, nulos e chave única."""
    assert len(calibrated_df) == 500
    assert tuple(calibrated_df.columns) == REQUIRED_COLUMNS
    assert int(calibrated_df.isna().sum().sum()) == 0
    assert calibrated_df["cohort_id"].nunique() == 500


def test_parse_bool_flag_handles_sim_nao_int_and_bool() -> None:
    """Valida conversão segura de Sim/Não, 0/1, bool e rejeição de erro."""
    assert parse_bool_flag(pd.Series(["Sim", "Nao", "Não"])).tolist() == [
        True,
        False,
        False,
    ]
    assert parse_bool_flag(pd.Series([1, 0, 1])).tolist() == [
        True,
        False,
        True,
    ]
    assert parse_bool_flag(pd.Series([True, False])).tolist() == [True, False]
    with pytest.raises(ValueError, match="inválidos"):
        parse_bool_flag(pd.Series(["talvez"]))


def test_mathematical_loss_identity(calibrated_df: pd.DataFrame) -> None:
    """Garante identidade exata entre perda total e soma dos 3 vetores."""
    components = (
        calibrated_df["svod_churn_loss_brl"]
        + calibrated_df["avod_ad_loss_brl"]
        + calibrated_df["cdn_egress_waste_brl"]
    )
    assert float(
        (calibrated_df["total_annual_loss_brl"] - components).abs().max()
    ) == 0.0

    mc = parse_bool_flag(calibrated_df["has_multi_cdn_ssai"])
    compliant = (
        mc
        & (calibrated_df["rebuffering_ratio_pct"] <= 0.50)
        & (calibrated_df["video_startup_time_sec"] <= 2.00)
        & (calibrated_df["ad_fill_rate_pct"] >= 88.0)
    )
    expected_av = np.where(
        compliant,
        0.0,
        np.round(
            calibrated_df["total_annual_loss_brl"]
            * np.where(mc, 0.48, 0.89)
        ),
    )
    assert float(
        (calibrated_df["avoidable_revenue_loss_brl"] - expected_av)
        .abs()
        .max()
    ) == 0.0


def test_tier_classifications_match_csv(calibrated_df: pd.DataFrame) -> None:
    """Valida 100% de aderência dos classificadores vetorizados ao CSV."""
    rebuf_ok = (
        calibrated_df["rebuffer_tier"].to_numpy()
        == classify_rebuffer_tiers(calibrated_df["rebuffering_ratio_pct"])
    )
    vst_ok = (
        calibrated_df["vst_tier"].to_numpy()
        == classify_vst_tiers(calibrated_df["video_startup_time_sec"])
    )
    mon_ok = (
        calibrated_df["monetization_tier"].to_numpy()
        == classify_monetization_tiers(
            calibrated_df["ad_fill_rate_pct"],
            calibrated_df["churn_30d_pct"],
        )
    )
    assert bool(rebuf_ok.all())
    assert bool(vst_ok.all())
    assert bool(mon_ok.all())


def test_baseline_kpis_and_q1_pareto_accuracy(
    calibrated_df: pd.DataFrame,
) -> None:
    """Confirma KPIs do baseline e concentração Pareto em Q1."""
    _, _, m = analyze_business_questions(calibrated_df)
    assert m["total_mau"] / 1e6 == pytest.approx(28.16, abs=0.05)
    assert m["total_annual_loss_brl"] / 1e6 == pytest.approx(733.17, abs=0.1)
    assert m["total_avoidable_loss_brl"] / 1e6 == pytest.approx(
        641.05, abs=0.1
    )
    assert m["avoidable_pct"] == pytest.approx(87.4, abs=0.1)
    assert m["avg_rebuffer_pct"] == pytest.approx(1.64, abs=0.01)
    assert m["avg_vst_sec"] == pytest.approx(3.50, abs=0.01)
    assert m["avg_ad_fill_pct"] == pytest.approx(77.3, abs=0.1)
    assert m["avg_churn_30d_pct"] == pytest.approx(7.78, abs=0.01)
    assert m["multi_cdn_pct"] == pytest.approx(47.8, abs=0.1)
    assert m["top2_verticals_share_pct"] == pytest.approx(73.6, abs=0.2)
    assert m["top2_platforms_share_pct"] == pytest.approx(64.2, abs=0.2)


def test_q2_causal_multi_cdn_and_qoe_breakpoint(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida causalidade Multi-CDN + SSAI e ruptura em Rebuffering > 1,5%."""
    _, _, m = analyze_business_questions(calibrated_df)
    assert m["rebuffer_speedup_factor"] == pytest.approx(7.8, abs=0.2)
    assert m["vst_speedup_factor"] == pytest.approx(3.5, abs=0.1)
    assert m["churn_reduction_factor"] == pytest.approx(3.6, abs=0.1)
    assert m["legacy_loss_multiplier"] == pytest.approx(45.9, abs=0.2)
    assert m["critical_qoe_loss_multiplier"] == pytest.approx(46.7, abs=0.2)


def test_q3_vectorized_streaming_4_0_targets_and_roi(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida metas Conviva/CTA-5004/IAB e retorno do Plano Streaming 4.0."""
    sim = simulate_streaming_4_0(calibrated_df)
    assert sim["impacted_cohorts"] == 363
    assert sim["total_capex_brl"] == 39_000_000
    assert sim["projected_rebuffer_pct"] <= 0.50
    assert sim["projected_rebuffer_pct"] == pytest.approx(0.42, abs=0.01)
    assert sim["projected_vst_sec"] <= 2.00
    assert sim["projected_vst_sec"] == pytest.approx(1.70, abs=0.02)
    assert sim["projected_ad_fill_pct"] >= 88.0
    assert sim["projected_ad_fill_pct"] == pytest.approx(91.2, abs=0.1)
    assert sim["projected_churn_30d_pct"] <= 4.50
    assert sim["projected_churn_30d_pct"] == pytest.approx(4.31, abs=0.02)
    assert sim["projected_critical_qoe_count"] == 0
    assert sim["gross_savings_brl"] / 1e6 == pytest.approx(542.16, abs=0.5)
    assert sim["roi_multiple"] == pytest.approx(13.90, abs=0.05)
    assert sim["payback_months"] == pytest.approx(0.9, abs=0.1)


def test_vectorized_generator_schema_and_determinism() -> None:
    """Verifica determinismo e integridade do gerador sintético vetorizado."""
    df_a = build_streaming_dataset(n_cohorts=120, seed=7)
    df_b = build_streaming_dataset(n_cohorts=120, seed=7)

    assert len(df_a) == 120
    assert tuple(df_a.columns) == REQUIRED_COLUMNS
    assert int(df_a.isna().sum().sum()) == 0
    assert set(df_a["has_multi_cdn_ssai"].unique()).issubset({"Sim", "Nao"})
    pd.testing.assert_frame_equal(df_a, df_b)

    diff = (
        df_a["total_annual_loss_brl"]
        - (
            df_a["svod_churn_loss_brl"]
            + df_a["avod_ad_loss_brl"]
            + df_a["cdn_egress_waste_brl"]
        )
    ).abs()
    assert float(diff.max()) == 0.0


def test_simulation_handles_sim_nao_bool_and_int_safely(
    calibrated_df: pd.DataFrame,
) -> None:
    """Garante paridade entre flag Sim/Nao, bool e int64."""
    mc_bool = parse_bool_flag(calibrated_df["has_multi_cdn_ssai"])
    df_str = calibrated_df.copy()
    df_bool = calibrated_df.copy()
    df_int = calibrated_df.copy()
    df_bool["has_multi_cdn_ssai"] = mc_bool
    df_int["has_multi_cdn_ssai"] = mc_bool.astype(np.int64)

    res_str = simulate_streaming_4_0(df_str)
    assert res_str == simulate_streaming_4_0(df_bool)
    assert res_str == simulate_streaming_4_0(df_int)


def test_export_executive_visuals_creates_png_and_cdn_htmls(
    calibrated_df: pd.DataFrame, tmp_path: Path
) -> None:
    """Confirma geração do PNG 300 DPI e 2 HTMLs Plotly CDN em tmp_path."""
    by_v, by_p, _ = analyze_business_questions(calibrated_df)
    sim = simulate_streaming_4_0(calibrated_df)
    q1_path, q2_path, q3_path = export_executive_visuals(
        calibrated_df, by_v, by_p, sim, output_dir=tmp_path
    )
    assert q1_path.exists() and q1_path.stat().st_size > 1_000
    for html_path in (q2_path, q3_path):
        assert html_path.exists() and html_path.stat().st_size > 1_000
        assert html_path.stat().st_size < 300_000
        assert "cdn.plot.ly" in html_path.read_text(encoding="utf-8")
