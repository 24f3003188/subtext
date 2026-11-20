from subtext.rules import solver as S
from subtext.spec.models import MarkKind
from subtext.spec.sampler import (
    DEFAULT_MARK_MIX,
    FamilyKnobs,
    catalogue,
    sample_claim_family,
    sample_family,
    sample_variant,
)

STD = S.load_pack("tpa_std")
DECISIVE = {MarkKind.STRIKE, MarkKind.STAMP_NONPAYABLE, MarkKind.NME, MarkKind.VALID_REINSTATE}


def test_catalogue_loads():
    cat = catalogue()
    assert len(cat) > 30 and {c.head for c in cat} == set(range(1, 9))


def test_family_is_deterministic():
    assert sample_family("F1", 42).model_dump_json() == sample_family("F1", 42).model_dump_json()
    assert sample_family("F1", 42).model_dump_json() != sample_family("F2", 42).model_dump_json()


def test_family_shape():
    k = FamilyKnobs()
    for i in range(10):
        fam = sample_family(f"F{i}", 7)
        assert k.min_lines <= len(fam.lines) <= k.max_lines
        assert [ln.sl for ln in fam.lines] == list(range(1, len(fam.lines) + 1))
        assert fam.policy_start <= fam.doa <= fam.policy_end
        assert all(ln.amount < 0 for ln in fam.lines if "return" in ln.particulars)


def test_variant_is_deterministic_and_marks_follow_mix():
    fam = sample_family("F1", 3)
    a, b = sample_variant(fam, "v1", 3), sample_variant(fam, "v1", 3)
    assert a.model_dump_json() == b.model_dump_json()
    kinds = [m for ms in a.bill_marks.values() for m in ms]
    assert sorted(kinds) == sorted(k for k, c in DEFAULT_MARK_MIX.items() for _ in range(c))
    assert all(fam.line(sl).nos > 0 for sl in a.bill_marks)        # never mark a return line


def test_placement_policy_middle_third_and_repeated_rows():
    for i in range(8):
        fam = sample_family(f"F{i}", 11)
        n = len(fam.lines)
        middle = {ln.sl for ln in fam.lines[n // 3: 2 * n // 3]}
        counts = {}
        for ln in fam.lines:
            counts.setdefault(ln.particulars, []).append(ln.sl)
        repeated = {sl for v in counts.values() if len(v) > 1 for sl in v}
        v = sample_variant(fam, "v1", 11)
        dec = {sl for sl, ms in v.bill_marks.items() if ms[0] in DECISIVE}
        assert dec & middle
        if repeated:
            assert dec & repeated


def test_claim_family_shares_printed_layer_and_is_diverse():
    cfs = sample_claim_family("F1", 2026, 5)
    assert len({cf.family.printed_hash() for cf in cfs}) == 1          # gate G3 invariant
    totals = [S.solve_total(cf, STD).value for cf in cfs]
    assert len(set(totals)) == len(totals)                              # twins really differ
    assert {S.solve_cashless(cf, STD).value for cf in cfs} == {"Yes", "No"}
