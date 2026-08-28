# Data inputs

Raw data are deliberately not duplicated in this repository. The configs
resolve the following files relative to the repository root, which matches the
existing `Desktop/Data` layout (see the `paths` block of `configs/active.yaml`):

| Purpose | Relative path |
|---|---|
| CRSP CIZ daily stock file (with delistings) | `../Data/crsp_daily_delistings_unprocessed.parquet` |
| WRDS monthly financial ratios archive | `../Data/svjqs83lfowx3sl2_csv.zip` |
| Compustat quarterly fundamentals archive | `../Data/rq7v2uonqqtvplwk_csv.zip` |
| IBES analyst recommendations archive | `../Data/skxnsjeoavdhvsfc_csv.zip` |
| IBES standardized unexpected earnings archive | `../Data/buqtztlobmvczu60_csv.zip` |
| Fama-French 5-factor daily file | `../Data/F-F_Research_Data_5_Factors_2x3_daily.csv` |
| Fama-French momentum daily file | `../Data/F-F_Momentum_Factor_daily.csv` |

The source archives are private inputs and should not be committed.

## Derived artifact: `ibes_ticker_bridge.parquet` (rebuilt, not shipped)

The home-made IBES ticker -> gvkey crosswalk is **not tracked**: it anchors
IBES/exchange tickers to gvkey via CUSIP, and identifier extracts derived
from the licensed archives are not redistributable. Build it once from your
own archives:

```powershell
python scripts/build_ibes_bridge.py
```

The build script asserts the crosswalk reproduces the recommendations-file
mapping exactly, so a rebuilt bridge is the bridge. What IS tracked is
`ibes_ticker_bridge.meta.json` — aggregate provenance only (source-file
stamps, row accounting, coverage rates, no identifiers) — so a rebuilt
bridge can be checked against the recorded counts. If the bridge is absent
at run time, the pipeline raises a `FileNotFoundError` naming this command
rather than degrading silently.

The IBES SUE extract identifies firms only by IBES/exchange ticker; with the
bridge, the runtime SUE mapping never loads the full recommendations archive
(which is otherwise only needed if recommendation *features* are enabled).
Rebuild whenever the recommendations, ratios, or fundamentals archives are
refreshed.

## Identifiers in shipped run artifacts

The tracked artifacts under `outputs/reports/` contain model outputs keyed
by CRSP PERMNO and rebalance date — scores, portfolio series, and
diagnostics. These are transformative results of the research, not extracts
of any licensed table: no raw CRSP, Compustat, or IBES fields, prices, or
security reference data are redistributed, and the identifier appears only
as the join key of the model's own predictions.
