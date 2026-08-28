"""Global configuration loaded from `configs/active.yaml` by default.

All numeric/structural parameters live in YAML so the runtime stays free of
hard-coded magic numbers. Set the env var ``LMOM_CONFIG`` to point at a
different YAML to sweep configurations without code changes.

Source provenance
-----------------
The `paths.*` entries below point at WRDS extracts whose filenames are opaque
download identifiers. Identified from their delivered schemas:

``data_file``
    CRSP US Stock Database, daily stock file, Flat File Format 2.0 ("CIZ"),
    with the security-information and delisting blocks joined:
    ``crsp.dsf_v2`` + ``crsp.stksecurityinfohist`` + ``crsp.stkdelists``.
    Two conventions this code depends on: raw ``DlyRet`` does NOT contain the
    delisting return -- CRSP delivers it as the separate ``DelRet`` field,
    measured from the last traded close, and ``data_loader._read_clean_crsp``
    compounds it into ``ret`` on the delisting row (verified on known cash
    deals: last close x (1 + DelRet) = the consideration paid). The PANEL's
    ``ret`` therefore embeds the payment, which is what
    ``labels.SOURCE_EMBEDS_DELISTING_RETURN`` asserts, and no consumer may
    apply ``DelRet`` a second time; and ``DlyFacPrc`` is a
    PER-EVENT price factor, not a cumulative one, so it is accumulated in
    ``data_loader._crsp_cumulative_adjustment_factor`` before any share count
    is normalised by it. ``SecurityBegDt`` is the start of the CRSP security
    record, not an IPO date, so ``listing_age_years`` is left-censored.
    ``DlyCap`` is in thousands of dollars.

``aux_ratios_file``
    Financial Ratios Suite by WRDS, "Financial Ratios: Firm Level"
    (``wrdsapps_finratio.firm_ratio``). Monthly on ``public_date``, which the
    provider already lags two months behind the accounting date. Carries BOTH
    gvkey and permno, which is why it is the source of the identifier bridge.
    Firm-level output is raw: the provider's winsorisation is applied only to
    its industry aggregates.

``aux_fundamentals_file``
    Compustat North America, Fundamentals Quarterly (``comp.fundq``) merged
    with the company header (``comp.company``); S&P Global Market
    Intelligence. Pre-filtered to indfmt=INDL, datafmt=STD, consol=C,
    popsrc=D. ``rdq`` is the first public report date and is the
    point-in-time guard; ``fundq`` is restated, not point-in-time in content.

``aux_sue_file``
    I/B/E/S Summary History, File 17 "Surprise History" (``ibes.surpsum``),
    LSEG. ``suescore`` = (actual - final consensus mean) / SD of constituent
    estimates. The delivered extract is 100% MEASURE=EPS, FISCALP=ANN, so the
    ``_4y`` windows span four ANNUAL announcements (~4 years).

``aux_recommendations_file``
    I/B/E/S Recommendations Summary (``ibes.recdsum``), LSEG. Contributes no
    feature; retained only as the IBES-ticker -> gvkey bridge for the SUE
    file. ``STATPERS`` is the Thursday before the third Friday of the month.

``ff_factors_daily_file`` / ``ff_momentum_daily_file``
    Ken French Data Library: "Fama/French 5 Factors (2x3) [Daily]" and
    "Momentum Factor (Mom) [Daily]". Both must be of the same vintage; French
    rebuilds the full history at each update.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import yaml


# ---------------------------------------------------------------------------
# Locate + load YAML
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CONFIG = ROOT / "configs" / "active.yaml"
_CONFIG_OVERRIDE = os.environ.get("LMOM_CONFIG")
CONFIG_FILE = Path(_CONFIG_OVERRIDE) if _CONFIG_OVERRIDE else _DEFAULT_CONFIG
if not CONFIG_FILE.is_absolute():
    CONFIG_FILE = ROOT / CONFIG_FILE
if not CONFIG_FILE.exists():
    raise FileNotFoundError(f"config file not found: {CONFIG_FILE}")

with CONFIG_FILE.open("r", encoding="utf-8") as fh:
    _CFG = yaml.safe_load(fh)


def _t(seq) -> Tuple:
    """Recursively convert lists to tuples (so dataclasses stay hashable)."""
    if isinstance(seq, list):
        return tuple(_t(x) for x in seq)
    return seq


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Typos fail loudly. Dataclass-backed sections already raise on unknown keys;
# this covers the two that are not dataclass-backed, a misspelt SECTION name and
# a misspelt `paths` key. Either would otherwise pass unnoticed -- a stray
# `ff3_dailyfile:` disables residual momentum without raising anywhere.
_KNOWN_SECTIONS = {"paths", "universe", "features", "labels", "splits", "backtest", "model", "gpu", "stats"}
_unknown_sections = sorted(set(_CFG) - _KNOWN_SECTIONS)
if _unknown_sections:
    raise ValueError(f"unknown config sections {_unknown_sections}; known sections are {sorted(_KNOWN_SECTIONS)}")

_KNOWN_PATH_KEYS = {
    "data_file", "data_source", "output_dir",
    "ff_factors_daily_file", "ff_momentum_daily_file",
    "aux_ratios_file", "mfr_file", "financial_ratios_file",
    "aux_fundamentals_file", "fundamentals_file",
    "aux_recommendations_file", "recommendations_file",
    "aux_sue_file", "sue_file",
    "aux_ibes_bridge_file", "ibes_bridge_file",
}
_paths = _CFG["paths"]
_unknown_paths = sorted(set(_paths) - _KNOWN_PATH_KEYS)
if _unknown_paths:
    raise ValueError(f"unknown keys in config section 'paths': {_unknown_paths}; known keys are {sorted(_KNOWN_PATH_KEYS)}")
DATA_FILE = ROOT / _paths["data_file"] if not Path(_paths["data_file"]).is_absolute() else Path(_paths["data_file"])
DATA_SOURCE: str = _paths.get("data_source", "crsp_parquet")
def _resolve(value):
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else ROOT / value


# Daily Fama-French factors used to residualise the momentum and mean-reversion
# feature blocks. The five-factor file and the momentum file are the two raw
# Ken French inputs; they are joined at load time rather than merged into a
# derived artifact, so provenance stays with the downloaded files and both are
# stamped in the cache signature.
FF_FACTORS_DAILY_FILE = _resolve(_paths.get("ff_factors_daily_file"))
FF_MOMENTUM_DAILY_FILE = _resolve(_paths.get("ff_momentum_daily_file"))
_aux_ratios_file = _paths.get("aux_ratios_file") or _paths.get("mfr_file") or _paths.get("financial_ratios_file")
AUX_RATIOS_FILE = None if not _aux_ratios_file else (
    ROOT / _aux_ratios_file if not Path(_aux_ratios_file).is_absolute() else Path(_aux_ratios_file)
)
_aux_fundamentals_file = _paths.get("aux_fundamentals_file") or _paths.get("fundamentals_file")
AUX_FUNDAMENTALS_FILE = None if not _aux_fundamentals_file else (
    ROOT / _aux_fundamentals_file if not Path(_aux_fundamentals_file).is_absolute() else Path(_aux_fundamentals_file)
)
_aux_recommendations_file = _paths.get("aux_recommendations_file") or _paths.get("recommendations_file")
AUX_RECOMMENDATIONS_FILE = None if not _aux_recommendations_file else (
    ROOT / _aux_recommendations_file if not Path(_aux_recommendations_file).is_absolute() else Path(_aux_recommendations_file)
)
_aux_sue_file = _paths.get("aux_sue_file") or _paths.get("sue_file")
AUX_SUE_FILE = None if not _aux_sue_file else (
    ROOT / _aux_sue_file if not Path(_aux_sue_file).is_absolute() else Path(_aux_sue_file)
)
# Home-made IBES ticker -> gvkey crosswalk, extracted once from the IBES
# recommendations file by scripts/build_ibes_bridge.py. This is what the SUE
# mapping consumes at runtime -- the full recommendations file is only needed
# to (re)build this artifact, or when recommendation FEATURES are enabled.
# Defaults to the repo-tracked artifact so no config carries the key.
_aux_ibes_bridge_file = _paths.get("aux_ibes_bridge_file") or _paths.get("ibes_bridge_file")
AUX_IBES_BRIDGE_FILE = (
    ROOT / "data" / "ibes_ticker_bridge.parquet" if not _aux_ibes_bridge_file
    else (ROOT / _aux_ibes_bridge_file if not Path(_aux_ibes_bridge_file).is_absolute() else Path(_aux_ibes_bridge_file))
)
OUTPUT_DIR = ROOT / _paths["output_dir"]
CACHE_DIR = OUTPUT_DIR / "cache"
MODELS_DIR = OUTPUT_DIR / "models"
PRED_DIR = OUTPUT_DIR / "predictions"
REPORTS_DIR = OUTPUT_DIR / "reports"
for _d in (CACHE_DIR, MODELS_DIR, PRED_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UniverseCfg:
    price_floor: float
    top_n: int
    min_history_days: int
    history_lookback_days: int
    rebalance_freq: str
    rebalance_day_of_month: int | None = None
    min_adv_dollar: float = 0.0
    adv_lookback_days: int = 20


@dataclass(frozen=True)
class FeatureCfg:
    return_horizons: tuple
    short_return_horizons: tuple
    vol_span: int
    macd_pairs: tuple
    macd_lags: tuple
    max_window: int
    winsor_lo: float
    winsor_hi: float
    no_gauss_features: tuple
    # 'raw'               total momentum only (ret_k, nret_k)
    # 'factor_residual'    residual momentum only, under those same names
    # 'residual_plus_raw'  both: resid_ret_k / resid_nret_k alongside ret_k /
    #                      nret_k. Required when `residual_factors` includes
    #                      `mom`, since residualising on the momentum factor
    #                      removes the momentum premium and the residual leg
    #                      alone would no longer carry it.
    momentum_feature_type: str = "raw"
    # Cumulative momentum as log rather than simple returns. Rank-invariant for
    # `ret_k` (every feature is ranked within date before the model), but it
    # does change the volatility-scaled `nret_k`.
    momentum_log_returns: bool = True
    residual_momentum_lookback_days: int = 252
    residual_momentum_min_obs: int = 126
    residual_use_industry_factor: bool = True
    # Systematic factors removed before the momentum and mean-reversion blocks
    # are formed. Any subset of the daily Ken French set
    # {mkt_rf, smb, hml, rmw, cma, mom} is accepted; `rf` is not a regressor, it
    # defines the excess return. Including `mom` residualises the momentum
    # feature against the momentum PREMIUM itself, leaving purely idiosyncratic
    # momentum -- a deliberate choice, and the one line to edit to revert to the
    # Blitz-Huij-Martens FF3 convention.
    residual_factors: tuple = ("mkt_rf", "smb", "hml", "rmw", "cma", "mom")
    enable_mean_reversion_features: bool = False
    mean_reversion_residual_windows: tuple = (5, 10, 21)
    mean_reversion_residual_beta_lookback_days: int = 252
    mean_reversion_residual_beta_min_obs: int = 126
    mean_reversion_include_path_features: bool = True
    mean_reversion_include_overnight_intraday: bool = True
    mean_reversion_include_trend_anchors: bool = True
    enable_max_feature: bool = True
    enable_sigma_feature: bool = True
    enable_kaufman_er_feature: bool = False
    enable_risk_style_features: bool = False
    risk_feature_windows: tuple = (63, 252)
    include_sector_onehot: bool = False
    enable_size_liquidity_features: bool = False
    enable_seasonality_features: bool = False
    enable_fundamental_features: bool = False
    enable_aux_fundamental_features: bool = False
    aux_fundamental_sources: tuple = ("mfr", "compustat")
    enable_aux_analyst_features: bool = False
    aux_analyst_sources: tuple = ("recommendations", "sue")
    aux_publication_lag_bdays: int = 1
    aux_mfr_stale_days: int = 120
    aux_stmt_stale_days: int = 548
    aux_recommendation_stale_days: int = 93
    aux_sue_stale_days: int = 548
    aux_industry_relative: bool = True
    aux_industry_min_peers: int = 20
    fundamental_share_change_windows: tuple = (63, 252)
    output_rank_modes: tuple = ("gaussian",)
    model_feature_mode: str = "gaussian"
    model_feature_include: tuple = field(default_factory=tuple)
    enable_dynamic_delta_features: bool = False
    dynamic_feature_set_version: str = "v1"
    target_rank_mode: str = "centered01"
    # Characteristics removed before the within-date rank transform. Discrete
    # counters, staleness ages, and binary flags collapse into a small number of
    # tied plateaus, and the position of those plateaus is not stable across
    # dates. Because the centred-percentile and inverse-normal mappings space
    # tied blocks differently, such variables respond to the representation
    # treatment for reasons unrelated to their economic content.
    drop_features: tuple = field(default_factory=tuple)


@dataclass(frozen=True)
class LabelCfg:
    # The label window is rebalance-to-rebalance: it runs from each rebalance
    # to the next one in the grid, so the horizon equals the holding period by
    # construction (19-23 trading days on the month-end calendar; 15 in
    # September 2001, and 23 is the measured maximum). There is no fixed-day
    # horizon knob; `splits.label_horizon_days` sizes the purge gap and must
    # bound the longest period in the grid -- 23 is a TIGHT bound, attained
    # and never exceeded, so raising the rebalance frequency requires
    # re-deriving it.
    n_bins: int
    strict_open_to_open: bool
    delisting_fallback_ret: float
    return_convention: str = "open_to_open"
    # ---- Action-aware delisting policy -------------------------------------
    # A security that leaves the panel is assigned an explicit terminal return
    # instead of being dropped. Acquisition-type deletions are settled at the
    # last observed price (the deal value is already reflected there), while
    # failure-type and unknown deletions are charged a performance-delisting
    # return.
    #
    # The split is keyed on CRSP CIZ `DelActionType`, NOT on the deletion
    # REASON: this was a numeric Compustat DLRSN list ("01", "04", "06", "09")
    # inherited from an earlier ingestion path, and it could never match the
    # mnemonics CIZ actually stores, so every unpaid delisting was charged the
    # performance return regardless of its cause. Measured on the vendor file
    # (21,363 events), mean DelRet by action is MER +0.92%, GEX +1.12%,
    # GLI +0.01% where a final payment was made, against GDR -13.71% with
    # 13.5% of that group below -50%. DelReasonType cannot carry the split --
    # 65% of events report UNAV -- and the liquidations that go unpaid are
    # exactly the GLI events with no final payment, which stay on the charged
    # side here.
    delisting_acquisition_ret: float = 0.0
    delisting_performance_ret: float = -0.30
    delisting_acquisition_actions: tuple = ("MER", "GEX")
    delisting_termination_grace_days: int = 10


@dataclass(frozen=True)
class SplitCfg:
    label_horizon_days: int
    embargo_days: int
    min_train_periods: int
    test_periods: int
    val_periods: int
    max_train_periods: int | None = None
    history_start: str | None = None
    evaluation_start: str | None = None
    # Minimum training months surviving the val carve-out and purge. Set in
    # monthly units to match the cadence: 24 cross-sections of ~1000 names is
    # ample for a first fit, and a higher floor would discard fold 0 entirely.
    min_train_after_purge: int = 24


@dataclass(frozen=True)
class BacktestCfg:
    long_pct: float
    short_pct: float
    min_side_names: int
    vol_target: float
    per_asset_lev_cap: float
    gross_leverage_cap: float
    execution_lag_days: int
    weeks_per_year: int
    pnl_aggregation: str
    tx_cost_bps: float
    apply_tx_costs: bool
    adv_lookback_days: int
    borrow_cost_bps_yr: float
    gross_execution_lag_days: int | None = None  # frictionless gross convention; defaults to execution_lag_days
    net_execution_lag_days: int | None = None    # costed implementation convention; defaults to execution_lag_days
    gross_return_convention: str | None = None   # defaults to labels.return_convention
    net_return_convention: str | None = "open_to_close"  # executable default: omit the post-signal overnight gap
    sector_neutralize: str = "off"
    periods_per_year: int | None = None
    # --- Realistic-cost extensions (all default to no-op so existing configs
    #     reproduce bit-for-bit; only the realistic config switches them on). ---
    initial_capital: float = 1_000_000.0      # AUM in USD; enters $-impact and share rounding only
    financing_spread_bps_yr: float = 0.0       # PB spread charged on the debit balance (long MV - 1)
    hard_to_borrow_bps_yr: float = 0.0         # extra annual borrow on hard-to-borrow shorts
    hard_to_borrow_adv_threshold: float = 0.0  # ADV ($) below which a short is treated hard-to-borrow
    # Dimensionless prefactor Y of the volatility-scaled square-root impact law:
    # cost per traded dollar = Y * sigma_daily * sqrt($traded / ADV). The
    # empirical range is Y in [0.4, 1] (Toth et al. 2011 estimate ~0.5 across
    # markets, with Sato-Kanazawa 2025 confirming the 1/2 exponent stock by
    # stock; the Grinold-Kahn convention sits near 0.7-1; realized
    # institutional desk data in Frazzini-Israel-Moskowitz 2018 supports the low
    # end for patient execution). 0.0 makes the field a no-op.
    impact_coef_sigma: float = 0.0
    enforce_integer_shares: bool = False
    weight_scheme: str = "inverse_vol"   # "inverse_vol" | "equal"       # round positions to whole shares (off by default)

    def annualization_periods(self) -> int:

        """Periods used for annualizing returns at the configured cadence."""
        value = self.periods_per_year if self.periods_per_year is not None else self.weeks_per_year
        return int(value)


def effective_execution_lag_days(cfg: BacktestCfg) -> int:
    """Return the configured lag for gross or costed net accounting.

    ``execution_lag_days`` remains a compatibility fallback for historical
    configurations. New configurations should state both regime-specific values.
    """
    configured = cfg.net_execution_lag_days if cfg.apply_tx_costs else cfg.gross_execution_lag_days
    return int(cfg.execution_lag_days if configured is None else configured)


def effective_return_convention(cfg: BacktestCfg, default: str) -> str:
    """Return the configured price window for gross or net evaluation.

    A costed net replay may use ``open_to_close`` to enter after the signal is
    observed, while the ideal gross benchmark remains contemporaneous
    ``close_to_close``. Historical configurations fall back to ``default``.
    """
    configured = cfg.net_return_convention if cfg.apply_tx_costs else cfg.gross_return_convention
    return str(default if configured is None else configured).strip().lower()


@dataclass(frozen=True)
class ModelCfg:
    kind: str = "mlp_lambdarank_ic"
    params: dict = field(default_factory=dict)
    mlp: dict = field(default_factory=dict)
    linear: dict = field(default_factory=dict)
    num_boost_round: int = 200
    early_stopping_rounds: int = 25
    seeds: tuple = (0, 1, 2, 3, 4)
    ensemble_method: str = "rank"
    refit_min_trees: int = 50


@dataclass(frozen=True)
class StatsCfg:
    newey_west_lag: int = 4


@dataclass(frozen=True)
class GpuCfg:
    enabled: str = "auto"          # "auto" | "on" | "off"
    device_id: int = 0
    use_quantile_dmatrix: bool = True
    cpu_threads: int = -1

    def is_active(self) -> bool:
        """True if CUDA should be used by GPU-capable models."""
        mode = (self.enabled or "auto").lower()
        if mode == "on":
            return True
        if mode == "off":
            return False
        # auto -> probe nvidia-smi once
        import shutil, subprocess
        if shutil.which("nvidia-smi") is None:
            return False
        try:
            subprocess.run(["nvidia-smi", "-L"], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=5)
            return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Singletons built from YAML
# ---------------------------------------------------------------------------
UNIVERSE = UniverseCfg(**_CFG["universe"])

_fc = dict(_CFG["features"])
_fc["return_horizons"] = _t(_fc["return_horizons"])
_fc["short_return_horizons"] = _t(_fc["short_return_horizons"])
_fc["macd_pairs"] = _t(_fc["macd_pairs"])
_fc["macd_lags"] = _t(_fc["macd_lags"])
_fc["no_gauss_features"] = _t(_fc.get("no_gauss_features", []))
_fc["risk_feature_windows"] = _t(_fc.get("risk_feature_windows", (63, 252)))
_fc["mean_reversion_residual_windows"] = _t(_fc.get("mean_reversion_residual_windows", (5, 10, 21)))
_fc["fundamental_share_change_windows"] = _t(_fc.get("fundamental_share_change_windows", (63, 252)))
_fc["output_rank_modes"] = _t(_fc.get("output_rank_modes", ("gaussian",)))
_fc["model_feature_include"] = _t(_fc.get("model_feature_include", ()))
_fc["drop_features"] = _t(_fc.get("drop_features", ()))
_fc["enable_dynamic_delta_features"] = bool(_fc.get("enable_dynamic_delta_features", False))
_fc["aux_fundamental_sources"] = _t(_fc.get("aux_fundamental_sources", ("mfr", "compustat")))
_fc["aux_analyst_sources"] = _t(_fc.get("aux_analyst_sources", ("recommendations", "sue")))
FEATURES = FeatureCfg(**_fc)

_lc = dict(_CFG["labels"])
if "delisting_acquisition_reasons" in _lc:
    # The numeric Compustat DLRSN list never matched the CIZ mnemonics the
    # panel stores, so a config still carrying it would silently select
    # nothing. Fail loudly rather than accept a knob that cannot bind.
    raise ValueError(
        "labels.delisting_acquisition_reasons was removed: the acquisition "
        "carve-out is keyed on CRSP CIZ DelActionType, not on the deletion "
        "reason. Use labels.delisting_acquisition_actions (default "
        f"{LabelCfg.delisting_acquisition_actions}) instead."
    )
if "delisting_acquisition_actions" in _lc:
    _lc["delisting_acquisition_actions"] = tuple(
        str(code).strip().upper() for code in _lc["delisting_acquisition_actions"]
    )
LABELS = LabelCfg(**_lc)
_sc = dict(_CFG["splits"])
# The cadence is monthly, so a config written with *_weeks keys is read as
# *_periods. Configs should use the *_periods names directly.
for _old, _new in (("min_train_weeks", "min_train_periods"), ("max_train_weeks", "max_train_periods"), ("test_weeks", "test_periods"), ("val_weeks", "val_periods")):
    if _old in _sc:
        _sc.setdefault(_new, _sc[_old])
        _sc.pop(_old, None)
SPLITS = SplitCfg(**_sc)
BACKTEST = BacktestCfg(**_CFG["backtest"])
PERIODS_PER_YEAR = BACKTEST.annualization_periods()

_mc = dict(_CFG["model"])
_mc["seeds"] = _t(_mc["seeds"])
MODEL = ModelCfg(**_mc)

STATS = StatsCfg(**_CFG.get("stats", {}))

GPU = GpuCfg(**_CFG.get("gpu", {}))
