from datetime import date

from conftest import M, make_cf

from subtext.rules import solver as S
from subtext.spec.models import FormAnswer

STD = S.load_pack("tpa_std")
ALT = S.load_pack("tpa_alt")


def test_gross_includes_return_lines():
    assert make_cf().family.gross == 1000 + 2000 + 3000 + 4000 + 5000 - 500


def test_std_disallow_and_total():
    cf = make_cf({1: [M.STRIKE], 2: [M.STAMP_NONPAYABLE], 3: [M.NME], 4: [M.UNDERLINE]})
    assert S.solve_disallowed(cf, STD).value == "1,2,3"
    assert S.solve_total(cf, STD).value == str(4000 + 5000 - 500)


def test_std_reinstatement_is_payable_and_traced():
    cf = make_cf({5: [M.VALID_REINSTATE]})
    assert S.solve_disallowed(cf, STD).value == ""
    assert S.solve_total(cf, STD).value == str(cf.family.gross)
    assert "bill:5:valid_reinstate" in S.solve_total(cf, STD).trace


def test_underline_is_not_in_trace():
    cf = make_cf({4: [M.UNDERLINE]})
    assert S.solve_total(cf, STD).trace == []


def test_precedence_allow_beats_disallow_in_std():
    cf = make_cf({1: [M.STRIKE, M.VALID_REINSTATE]})
    assert S.solve_disallowed(cf, STD).value == ""


def test_alt_pack_same_ink_different_meaning():
    cf = make_cf({1: [M.STRIKE], 2: [M.X_MARGIN], 3: [M.CIRCLE_QUERY], 4: [M.NME]})
    assert S.solve_disallowed(cf, ALT).value == "2,4"           # strike has no effect under tpa_alt
    assert S.solve_queried(cf, ALT).value == "3"
    assert S.solve_total(cf, ALT).value == str(cf.family.gross - 2000 - 4000)
    assert S.solve_disallowed(cf, STD).value == "1,4"           # ...but does under tpa_std


def test_with_effects_perturbation():
    cf = make_cf({2: [M.STAMP_NONPAYABLE]})
    blind = STD.with_effects(stamp_nonpayable="none")
    assert S.solve_total(cf, blind).value == str(cf.family.gross)
    assert S.solve_total(cf, STD).value == str(cf.family.gross - 2000)


def test_cashless_all_conditions_met():
    a = S.solve_cashless(make_cf(), STD)
    assert a.value == "Yes" and a.detail["failures"] == []


def test_cashless_each_failure():
    assert S.solve_cashless_failures(make_cf(hosp_type=FormAnswer(value="Non Network")), STD).value == "network"
    assert S.solve_cashless_failures(make_cf(insured_signed=False), STD).value == "insured_signature"
    rta = make_cf(cause=FormAnswer(value="Injury"), injury_cause=FormAnswer(value="Road Traffic Accident"),
                  fir=FormAnswer(value="No"))
    assert S.solve_cashless_failures(rta, STD).value == "fir_for_rta"
    self_inf = make_cf(cause=FormAnswer(value="Injury"), injury_cause=FormAnswer(value="Self-inflicted"))
    assert S.solve_cashless(self_inf, STD).value == "Yes"      # FIR only required for RTA


def test_cashless_period_and_multiple_failures():
    cf = make_cf(hosp_type=FormAnswer(value="Non Network"), insured_signed=False)
    cf.family.doa = date(2027, 5, 1)
    assert S.solve_cashless_failures(cf, STD).value == "network,insured_signature,admission_in_period"


def test_cancelled_tick_does_not_count():
    cf = make_cf(hosp_type=FormAnswer(value="Non Network", cancelled=["Network"]))
    assert S.solve_cashless(cf, STD).value == "No"
    assert S.solve_form_choice(make_cf(), "room").value == "Twin sharing"


def test_pack_sha_is_stable():
    assert STD.sha == S.load_pack("tpa_std").sha and len(STD.sha) == 12
