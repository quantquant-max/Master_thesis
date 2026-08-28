"""Generate the feature-inventory longtable for Appendix A.

Definitions are transcribed from src/features.py and src/auxiliary_data.py.
The script ASSERTS that the definition map exactly covers the feature list the
model actually consumed (metadata.json), so a feature added to the code without
a definition here fails loudly instead of silently vanishing from the thesis.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
META = ROOT / "outputs/reports/runs/repr_mlp_ranknet__x_int/metadata.json"

# ---------------------------------------------------------------------------
# family -> [(name, definition)]  -- transcribed from the code, line by line
# ---------------------------------------------------------------------------
FAMILIES: dict[str, list[tuple[str, str]]] = {}

FAMILIES["Total momentum"] = [
    (f"ret_{k}", rf"Cumulative log return from {k} trading days before the "
                 rf"rebalance to 21 days before it, "
                 rf"$\log(P_{{\tau-21}}/P_{{\tau-{k}}})$: the strict "
                 rf"{k // 21}-1 window of \citet{{jegadeesh1993returns}}, skipping "
                 rf"the reversal month.")
    for k in (63, 126, 252)
] + [
    (f"nret_{k}", rf"\texttt{{ret\_{k}}} divided by $\hat\sigma\sqrt{{{k - 21}}}$, "
                  rf"where $\hat\sigma$ is the 63-day exponentially weighted daily "
                  rf"return volatility and {k - 21} is the formation length.")
    for k in (63, 126, 252)
] + [
    ("ret_63_252_spread", r"\texttt{ret\_63} minus \texttt{ret\_252}: the slope of the "
                          r"momentum term structure, positive when recent momentum "
                          r"exceeds the annual measure. In logs this telescopes to "
                          r"minus the return over months 3--12."),
    ("ret_126_252_spread", r"\texttt{ret\_126} minus \texttt{ret\_252}, the same slope "
                           r"measured at the six-month point; in logs, minus the "
                           r"intermediate-horizon return over months 6--12."),
]

FAMILIES["Residual momentum"] = [
    (f"resid_ret_{k}", rf"Compounded daily residuals from {k} trading days before "
                       rf"the rebalance to 21 days before it (the same strict "
                       rf"{k // 21}-1 window as \texttt{{ret\_{k}}}, so short-term "
                       rf"reversal cannot contaminate the window), from a rolling "
                       rf"252-day regression of daily excess returns on the five "
                       rf"Fama-French factors, the momentum factor, and the "
                       rf"equal-weighted return of the firm's industry peers.")
    for k in (63, 126, 252)
] + [
    (f"resid_nret_{k}", rf"\texttt{{resid\_ret\_{k}}} scaled by the trailing residual "
                        rf"volatility times $\sqrt{{{k - 21}}}$, the formation length.")
    for k in (63, 126, 252)
]

_MACD_PAIRS = ((8, 24), (16, 48), (32, 96))
FAMILIES["Trend (MACD and moving averages)"] = [
    (f"macd_S{S}L{L}_lag{lag}",
     rf"Moving-average convergence-divergence signal for the span pair "
     rf"$({S},{L})$, normalised and observed {lag} trading days before the "
     rf"rebalance." if lag else
     rf"Moving-average convergence-divergence signal for the span pair "
     rf"$({S},{L})$, normalised, observed at the rebalance date.")
    for (S, L) in _MACD_PAIRS for lag in (0, 21, 63, 126, 252)
] + [
    ("macd_composite", r"Mean across the three span pairs of the response-shaped MACD "
                       r"signal $\phi(y)=y\,e^{-y^2/4}/0.89$, which damps extreme "
                       r"readings before aggregation \citep{baz2015dissecting}."),
    ("macd_S8L24_accel_0_21", r"\texttt{macd\_S8L24\_lag0} minus "
                              r"\texttt{macd\_S8L24\_lag21}: one-month acceleration of "
                              r"the fast trend signal."),
    ("macd_S8L24_accel_21_63", r"\texttt{macd\_S8L24\_lag21} minus "
                               r"\texttt{macd\_S8L24\_lag63}: the same acceleration "
                               r"measured one month earlier, giving trend curvature."),
    ("macd_S16L48_accel_0_21", r"One-month acceleration of the medium-speed trend "
                               r"signal."),
    ("macd_S32L96_accel_0_21", r"One-month acceleration of the slow trend signal."),
    ("dist_to_ma_200", r"$P_\tau$ divided by its 200-day moving average, minus one."),
    ("ma_50_to_200", r"The 50-day moving average divided by the 200-day moving "
                     r"average, minus one: a trend-regime anchor."),
] + [
    (f"ker_{k}", rf"Kaufman efficiency ratio over {k} trading days: the absolute net "
                 rf"price change $|P_\tau-P_{{\tau-{k}}}|$ divided by the summed "
                 rf"absolute daily changes over the same window. Bounded in $[0,1]$, "
                 rf"it is near one when a move is achieved in a straight line and near "
                 rf"zero when the same net move is achieved through a noisy path, so "
                 rf"it separates trend quality from trend size.")
    for k in (63, 126, 252)
]

FAMILIES["Mean reversion: residual shocks"] = [
    (f"resid_cum_{k}", rf"Sum of the last {k} daily residuals, using betas from the "
                       rf"trailing 252-day window described above.")
    for k in (5, 10, 21)
] + [
    (f"resid_z_{k}_252", rf"\texttt{{resid\_cum\_{k}}} standardised by the trailing "
                         rf"252-day residual volatility scaled to a {k}-day horizon.")
    for k in (5, 10, 21)
]

FAMILIES["Mean reversion: path shape"] = [
    ("resid_worst_1d_21", r"Minimum single-day residual over the trailing 21 days."),
    ("resid_best_1d_21", r"Maximum single-day residual over the trailing 21 days."),
    ("resid_downside_vol_21", r"Root mean square of the negative parts of the 21 daily "
                              r"residuals, $\sqrt{\overline{\min(e_t,0)^2}}$: downside "
                              r"dispersion of the idiosyncratic shock, which separates "
                              r"a name that fell steadily from one that fell in a "
                              r"single jump."),
    ("resid_autocorr1_21", r"First-order autocorrelation of the 21 daily residuals. "
                           r"Negative values indicate day-to-day reversal in the "
                           r"idiosyncratic component, positive values indicate "
                           r"continuation."),
    ("resid_sign_flip_rate_21", r"Fraction of consecutive residual pairs within the "
                                r"21-day window whose signs differ, a non-parametric "
                                r"counterpart to the autocorrelation."),
    ("overnight_ret_5", r"Compounded overnight return $\prod(1+O_t/C_{t-1}-1)-1$ over "
                        r"five days. Days whose open is imputed from the close are "
                        r"excluded rather than booked as overnight moves."),
    ("overnight_ret_21", r"The same compounded overnight return over 21 days."),
    ("intraday_ret_5", r"Compounded intraday return $\prod(C_t/O_t)-1$ over five days. "
                       r"Together with the overnight leg this decomposes the total "
                       r"return into the two segments, which reverse at different "
                       r"speeds."),
    ("intraday_ret_21", r"The same compounded intraday return over 21 days."),
    ("close_location_21", r"Position of the closing price within the trailing 21-day "
                          r"intraday range, $(P_\tau-\min_{21}L_t)/(\max_{21}H_t-"
                          r"\min_{21}L_t)$ with $L_t$/$H_t$ the adjusted daily low and "
                          r"high, equal to zero at the low and one at the high."),
    ("drawdown_from_21d_high", r"$P_\tau$ divided by the 21-day maximum price, minus "
                               r"one."),
    ("bounce_from_21d_low", r"$P_\tau$ divided by the 21-day minimum price, minus one."),
    ("days_since_21d_low", r"Number of trading days since the 21-day minimum price was "
                           r"set. Resolves into roughly twenty levels; retained and "
                           r"discussed in \Cref{sec:data-features}."),
    ("resid_cum_21_chg_1m", r"Change in \texttt{resid\_cum\_21} from the previous "
                            r"rebalance: whether the residual shock is building or "
                            r"decaying."),
    ("bounce_from_21d_low_chg_1m", r"Change in \texttt{bounce\_from\_21d\_low} from the "
                                   r"previous rebalance, capturing the transition of "
                                   r"the name's position relative to its recent low."),
]

FAMILIES["Risk and style"] = [
    (f"beta_mkt_{w}", rf"Rolling {w}-day beta of daily excess returns on the "
                      rf"value-weighted Ken French market factor, computed as "
                      rf"$\mathrm{{cov}}/\mathrm{{var}}$.")
    for w in (63, 252)
] + [
    (f"downside_beta_{w}", rf"The same beta re-estimated over the subset of the "
                           rf"trailing {w} days on which the market factor is below "
                           rf"its own window mean \citep{{ang2006downside}}.")
    for w in (63, 252)
] + [
    (f"idio_vol_{w}", rf"Annualised standard deviation over the trailing {w} days of "
                      rf"the residuals from the factor model used throughout (five "
                      rf"Fama-French factors, momentum, and the industry peer "
                      rf"return), so idiosyncratic volatility and the residual "
                      rf"momentum/reversal features share one definition of "
                      rf"idiosyncratic.")
    for w in (63, 252)
] + [
    (f"ret_skew_{w}", rf"Skewness of daily returns over the trailing {w} days.")
    for w in (63, 252)
] + [
    (f"crash_min_{w}", rf"Minimum single-day return over the trailing {w} days.")
    for w in (63, 252)
] + [
    (f"drawdown_from_{w}d_high", rf"$P_\tau$ divided by the {w}-day maximum price, "
                                 rf"minus one.")
    for w in (63, 252)
] + [
    ("max_21", r"Maximum single-day return over the trailing 21 days: the lottery or "
               r"MAX characteristic of \citet{bali2011maxing}, included so that the "
               r"surface carries the demand-for-skewness channel alongside the "
               r"volatility measures."),
    ("sigma_an_63", r"Annualised volatility from the 63-day exponentially weighted "
                    r"daily return variance, $\hat\sigma\sqrt{252}$. This is the same "
                    r"estimate used for inverse-volatility sizing in "
                    r"\Cref{ch:construction}."),
]

FAMILIES["Liquidity and size"] = [
    ("log_mcap", r"$\log(1+\text{market capitalisation})$ at the rebalance date."),
    ("log_adv20", r"$\log(1+\text{20-day average dollar volume})$."),
    ("adv_shock_5_63", r"Five-day average dollar volume divided by its 63-day average: "
                       r"a short-horizon volume surprise, distinct from the turnover "
                       r"shock below in that it is not normalised by shares "
                       r"outstanding."),
    ("amihud_63", r"63-day mean of the daily Amihud ratio "
                  r"$|r_t|/\text{dollar volume}_t$ \citep{amihud2002illiquidity}: "
                  r"the quarterly counterpart of \texttt{amihud\_21}."),
    ("amihud_21", r"21-day mean of the daily Amihud ratio."),
    ("amihud_z_21_252", r"Time-series $z$-score of $\log(\texttt{amihud\_21})$ over a "
                        r"trailing 252-day window: illiquidity relative to the name's "
                        r"own recent norm rather than the cross-section."),
    ("turnover_21", r"21-day mean of daily share turnover (shares traded divided by "
                    r"shares outstanding)."),
    ("turnover_63", r"63-day mean of daily share turnover: the quarterly counterpart "
                    r"of \texttt{turnover\_21}."),
    ("turnover_shock_5_63", r"Five-day mean turnover divided by its 63-day mean."),
    ("listing_age_years", r"Years between the start of the security's CRSP record "
                          r"(\texttt{SecurityBegDt}) and the rebalance date, floored at "
                          r"zero. This is an age within CRSP coverage rather than an age "
                          r"since flotation, and is left-censored for securities already "
                          r"listed when coverage begins."),
    ("net_share_issuance_63", r"Split-adjusted shares outstanding divided by their "
                              r"value 63 trading days earlier, minus one."),
    ("net_share_issuance_252", r"The same issuance measure over 252 trading days."),
]

FAMILIES["Seasonality"] = [
    ("month_sin", r"$\sin(2\pi m/12)$ for calendar month $m$ of the rebalance date."),
    ("month_cos", r"$\cos(2\pi m/12)$. The pair encodes the month on a circle so that "
                  r"December and January are adjacent. These two columns are the sole "
                  r"exception to the rank mapping of \Cref{sec:meth-representation}: "
                  r"they are already bounded and equally spaced by construction, and "
                  r"they enter the model on their native $[-1,1]$ scale in every arm, "
                  r"so the representation treatment does not apply to them."),
]

_FUND = [
    ("fund_bm", "Book-to-market equity"),
    ("fund_ep_exi", "Earnings-to-price excluding extraordinary items"),
    ("fund_ep_inc", "Earnings-to-price including extraordinary items"),
    ("fund_cf_to_price", "Cash flow to price"),
    ("fund_ebitda_to_ev", "EBITDA to enterprise value"),
    ("fund_roa", "Return on assets"),
    ("fund_roe", "Return on equity"),
    ("fund_gp_to_assets", "Gross profitability: gross profit over total assets"),
    ("fund_asset_turnover", "Asset turnover"),
    ("fund_capex_to_assets", "Capital expenditure to total assets"),
    ("fund_asset_growth_yoy", "Year-on-year growth in total assets"),
    ("fund_debt_to_equity", "Debt to equity (ratio file)"),
    ("fund_stmt_accruals", "Accruals computed from statement-level data"),
    ("fund_stmt_debt_to_equity", "Debt to equity computed from statement-level data"),
]
_fund_rows = [(n, d + r", as of the most recent point-in-time observation admissible "
                    r"under the availability rules of \Cref{sec:data-features}.")
              for n, d in _FUND]
_fund_rows += [(n + "_ind_centered",
                r"Within-date rank of \texttt{" + n.replace("_", r"\_") +
                r"} centred within the firm's industry, formed only where at least "
                r"twenty contemporaneous peers are available.")
               for n, _ in _FUND]
_CHG = [("fund_roe_chg_12m", 12), ("fund_roa_chg_12m", 12), ("fund_gp_to_assets_chg_12m", 12),
        ("fund_asset_turnover_chg_12m", 12), ("fund_debt_to_equity_chg_12m", 12),
        ("fund_stmt_accruals_chg_12m", 12),
        ("fund_bm_chg_6m", 6), ("fund_ep_exi_chg_6m", 6),
        ("fund_cf_to_price_chg_6m", 6), ("fund_ep_inc_chg_6m", 6),
        ("fund_ebitda_to_ev_chg_6m", 6), ("fund_ep_exi_chg_12m", 12),
        ("fund_cf_to_price_chg_12m", 12), ("fund_asset_growth_yoy_chg_12m", 12),
        ("fund_capex_to_assets_chg_12m", 12),
        ("fund_stmt_debt_to_equity_chg_12m", 12)]
_fund_rows += [(n, rf"Change in the corresponding level characteristic over the "
                   rf"trailing {m} monthly rebalances.")
               for n, m in _CHG]
FAMILIES["Fundamentals"] = _fund_rows

_SUE = [
    ("analyst_sue_score", r"Standardised unexpected earnings at the most recent "
                          r"admissible announcement."),
    ("analyst_sue_abs_score", r"Absolute value of the surprise score, a magnitude "
                              r"measure that does not distinguish direction."),
    ("analyst_sue_surprise_to_estimate", r"Earnings surprise scaled by the consensus "
                                         r"estimate."),
    ("analyst_sue_score_avg_4y", r"Mean surprise score over the four most recent "
                                 r"consecutive annual announcements (the delivered "
                                 r"file contains annual periods only, hence the "
                                 r"\texttt{\_4y} suffix)."),
    ("analyst_sue_score_std_4y", r"Standard deviation of the surprise score over the "
                                 r"same four announcements: the consistency of the "
                                 r"surprise series."),
    ("analyst_sue_score_chg_4y", r"Change in the surprise score across four annual "
                                 r"announcements."),
]
FAMILIES["Analyst surprise"] = _SUE + [
    (n + "_ind_centered",
     r"Industry-centred counterpart of \texttt{" + n.replace("_", r"\_") + r"}.")
    for n, _ in _SUE
]

# ---------------------------------------------------------------------------
# Verify against what the model actually consumed
# ---------------------------------------------------------------------------
actual = {re.sub(r"^[gucn]_", "", c) for c in json.loads(META.read_text())["feature_columns"]}
documented = [n for rows in FAMILIES.values() for n, _ in rows]

missing = sorted(actual - set(documented))
extra = sorted(set(documented) - actual)
dupes = sorted({n for n in documented if documented.count(n) > 1})

print(f"code features   : {len(actual)}")
print(f"documented rows : {len(documented)}")
if missing:
    print(f"\nFAIL - in code, not documented ({len(missing)}):")
    for n in missing:
        print("   ", n)
if extra:
    print(f"\nFAIL - documented, not in code ({len(extra)}):")
    for n in extra:
        print("   ", n)
if dupes:
    print(f"\nFAIL - duplicated ({len(dupes)}): {dupes}")
if missing or extra or dupes:
    sys.exit(1)
print("\nOK - the inventory covers the admitted surface exactly.")

# ---------------------------------------------------------------------------
# Emit LaTeX
# ---------------------------------------------------------------------------
def esc(name: str) -> str:
    """Typewriter name that is allowed to wrap inside its column.

    TeX treats `a\\_b\\_c` as one unbreakable word, so the longest identifiers
    ran past the right margin even though the column is a `p{}` wide enough for
    them: there was simply nowhere to break. An `\\allowbreak` after each
    underscore gives the line breaker a legal point, and prints nothing.
    """
    return r"\texttt{" + name.replace("_", r"\_\allowbreak{}") + "}"

lines = [
    r"\begin{small}",
    # Ragged right in both columns: justifying a narrow p{} column over
    # definitions this long stretches interword space to badness 10000.
    r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.30\textwidth}>{\raggedright\arraybackslash}p{0.64\textwidth}@{}}",
    r"\caption[Admitted characteristic inventory]{Complete inventory of the "
    r"\num{144} admitted characteristics, grouped by family. Windows are in trading "
    r"days unless stated otherwise. Every characteristic is mapped to a within-date "
    r"rank before the model sees it, under the encoding of "
    r"\Cref{sec:meth-representation}; the two seasonality columns are the sole "
    r"exception and are noted as such.}\label{tab:feature-inventory}\\",
    r"\toprule",
    r"\textbf{Characteristic} & \textbf{Definition} \\",
    r"\midrule",
    r"\endfirsthead",
    r"\multicolumn{2}{@{}l}{\emph{\Cref{tab:feature-inventory} continued}}\\",
    r"\toprule",
    r"\textbf{Characteristic} & \textbf{Definition} \\",
    r"\midrule",
    r"\endhead",
    r"\midrule",
    r"\multicolumn{2}{r@{}}{\emph{continued overleaf}}\\",
    r"\endfoot",
    r"\bottomrule",
    r"\endlastfoot",
]
for fam, rows in FAMILIES.items():
    lines.append(r"\addlinespace")
    lines.append(rf"\multicolumn{{2}}{{@{{}}l}}{{\textbf{{{fam}}} "
                 rf"({len(rows)} columns)}}\\")
    lines.append(r"\addlinespace[2pt]")
    for name, definition in rows:
        lines.append(f"{esc(name)} & {definition} \\\\")
lines += [r"\end{longtable}", r"\end{small}"]

out = ROOT / "thesis/master_thesis/chapters/_feature_inventory_table.tex"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {out}  ({len(documented)} rows, {len(FAMILIES)} families)")
for fam, rows in FAMILIES.items():
    print(f"   {len(rows):3d}  {fam}")
