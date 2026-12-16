"""Every headline number in the Final Report is re-derived from raw files and gated."""
from pravah import evidence


def test_real_evidence_rebuilds_and_matches_report():
    assert evidence.main([]) == 0
