"""Two features whose sign was inverted for an economically distinct subgroup.

Both defects share a shape: a ratio whose denominator can be negative, divided
without regard to that, so an entire class of firm received the opposite of the
intended ordering. Neither is visible in an aggregate diagnostic -- the
cross-sectional mean and the coverage rate are unchanged -- which is why they
are pinned here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.auxiliary_data import _enterprise_value_yield, _surprise_to_estimate


# ---------------------------------------------------------------------------
# EBITDA / enterprise value
# ---------------------------------------------------------------------------
def _yield(evm, debt_ebitda=None):
    e = pd.Series(evm, dtype="float64")
    d = None if debt_ebitda is None else pd.Series(debt_ebitda, dtype="float64")
    return _enterprise_value_yield(e, d)


def test_an_ordinary_firm_keeps_its_positive_yield():
    # EV > 0, EBITDA > 0: multiple 10 -> yield 0.10, higher means cheaper.
    assert _yield([10.0], [2.0]).iloc[0] == pytest.approx(0.10)


def test_a_distressed_firm_stays_in_the_bad_tail():
    """The deliberate mfr-v2 behaviour: negative EBITDA earns a negative yield.

    This must survive the negative-EV fix, otherwise distressed names go back
    to NaN and the median fill parks them mid-pack.
    """
    assert _yield([-10.0], [-2.0]).iloc[0] == pytest.approx(-0.10)


def test_a_profitable_negative_enterprise_value_firm_is_not_ranked_worst():
    """Net cash above market value: the cheapest case, previously the dearest.

    evm < 0 with EBITDA > 0 means EV < 0. The signed inverse gave these firms a
    large negative yield, placing them below every distressed name.
    """
    got = _yield([-10.0], [2.0]).iloc[0]
    assert np.isnan(got), f"negative-EV firm still carries a yield of {got}"


def test_a_loss_making_negative_enterprise_value_firm_is_not_ranked_cheap():
    """The mirror case: evm > 0 through two negatives, previously read as cheap."""
    assert np.isnan(_yield([10.0], [-2.0]).iloc[0])


def test_an_undeterminable_ebitda_sign_keeps_the_signed_inverse():
    """With no field able to resolve the sign, the old behaviour stands.

    Note this is the LAST resort, not a benign default: firms reporting no debt
    are 6.6x more cash-rich than the rest of the file, so the bucket is enriched
    in negative-EV names. The margin fallback below resolves 92.8% of it.
    """
    assert _yield([-10.0], [np.nan]).iloc[0] == pytest.approx(-0.10)
    assert _yield([-10.0], [0.0]).iloc[0] == pytest.approx(-0.10)


def test_without_the_debt_column_behaviour_is_unchanged():
    """Older cached extracts have no debt_ebitda; they must still build."""
    assert _yield([-10.0], None).iloc[0] == pytest.approx(-0.10)


def test_the_four_sign_quadrants_together():
    out = _yield([10.0, -10.0, -10.0, 10.0], [2.0, -2.0, 2.0, -2.0])
    assert out.iloc[0] == pytest.approx(0.10)     # EV>0 EBITDA>0
    assert out.iloc[1] == pytest.approx(-0.10)    # EV>0 EBITDA<0  distressed
    assert np.isnan(out.iloc[2])                  # EV<0 EBITDA>0  cash-rich
    assert np.isnan(out.iloc[3])                  # EV<0 EBITDA<0


# ---------------------------------------------------------------------------
# Earnings surprise relative to the consensus
# ---------------------------------------------------------------------------
def _surprise(actual, consensus):
    return _surprise_to_estimate(pd.Series(actual, dtype="float64"),
                                 pd.Series(consensus, dtype="float64"))


def test_a_beat_is_positive_even_against_a_negative_consensus():
    """Expected a $1.00 loss, lost $0.50: a beat, and it must read as one."""
    assert _surprise([-0.50], [-1.00]).iloc[0] == pytest.approx(0.50)


def test_a_miss_is_negative_even_against_a_negative_consensus():
    assert _surprise([-1.50], [-1.00]).iloc[0] == pytest.approx(-0.50)


def test_positive_consensus_observations_are_unchanged():
    assert _surprise([1.50], [1.00]).iloc[0] == pytest.approx(0.50)
    assert _surprise([0.50], [1.00]).iloc[0] == pytest.approx(-0.50)


def test_the_sign_of_the_surprise_never_depends_on_the_sign_of_the_estimate():
    """The property the old form violated: same beat, either side of zero."""
    beat_pos = _surprise([1.10], [1.00]).iloc[0]
    beat_neg = _surprise([-0.90], [-1.00]).iloc[0]
    assert beat_pos > 0 and beat_neg > 0
    assert beat_pos == pytest.approx(beat_neg)


def test_a_near_zero_consensus_is_masked_rather_than_exploded():
    assert np.isnan(_surprise([0.50], [0.001]).iloc[0])


# ---------------------------------------------------------------------------
# The EBITDA-margin fallback for firms that report no debt
# ---------------------------------------------------------------------------
def _yield3(evm, debt_ebitda, opmbd):
    return _enterprise_value_yield(
        pd.Series(evm, dtype="float64"),
        pd.Series(debt_ebitda, dtype="float64"),
        pd.Series(opmbd, dtype="float64"),
    )


def test_the_margin_resolves_a_debt_free_negative_ev_firm():
    """No debt reported, so debt_ebitda is uninformative; the margin decides.

    This bucket is 6.6x more cash-rich than the rest of the file, so it is
    enriched in exactly the negative-EV names the guard exists for -- waving it
    through would have left the largest share of them mis-signed.
    """
    assert np.isnan(_yield3([-10.0], [0.0], [0.20]).iloc[0])     # EV<0, EBITDA>0
    assert np.isnan(_yield3([-10.0], [np.nan], [0.20]).iloc[0])


def test_the_margin_does_not_mask_a_debt_free_distressed_firm():
    """Negative margin means negative EBITDA, so evm<0 implies EV>0: keep it."""
    assert _yield3([-10.0], [0.0], [-0.20]).iloc[0] == pytest.approx(-0.10)


def test_the_margin_is_only_a_fallback_and_never_overrides_the_debt_ratio():
    """debt_ebitda is exact (EBITDA cancels); the margin must not overrule it."""
    # debt_ebitda says EBITDA<0 -> EV>0 -> keep, even though opmbd disagrees.
    assert _yield3([-10.0], [-2.0], [0.20]).iloc[0] == pytest.approx(-0.10)


def test_neither_field_available_keeps_the_signed_inverse():
    assert _yield3([-10.0], [np.nan], [np.nan]).iloc[0] == pytest.approx(-0.10)
    assert _yield3([-10.0], [0.0], [0.0]).iloc[0] == pytest.approx(-0.10)
