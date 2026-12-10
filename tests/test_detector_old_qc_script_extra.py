# More tests for detector/test_prepare_qc.py: what it prints when a check FAILS.
# The normal test only covers the happy path. Here we swap in broken versions of
# the gate functions so every check fails, and make sure the failures are reported.

import test_prepare_qc


def test_failing_gate_is_reported(capsys, monkeypatch):
    # pretend qc_image lets every image in, so the "excluded" cases fail
    monkeypatch.setattr(test_prepare_qc, "qc_image", lambda codes: ("ok",))
    result = test_prepare_qc.main()
    printed = capsys.readouterr().out
    assert result == 1
    assert "[FAIL] n= 33  excluded 33 boxes, so one code repeats" in printed
    assert "SOME TESTS FAILED" in printed


def test_build_that_rejects_everything_is_reported(capsys, monkeypatch):
    # pretend verify_build complains about every dataset, even clean ones
    monkeypatch.setattr(test_prepare_qc, "verify_build",
                        lambda tmp, single_class: ["boom one", "boom two", "boom three"])
    result = test_prepare_qc.main()
    printed = capsys.readouterr().out
    assert result == 1
    assert "[FAIL] 1-class  a clean full mouth is accepted" in printed
    assert "expected clean, got ['boom one', 'boom two']" in printed


def test_build_that_rejects_nothing_is_reported(capsys, monkeypatch):
    # pretend verify_build never finds anything wrong, so the defect cases fail
    monkeypatch.setattr(test_prepare_qc, "verify_build", lambda tmp, single_class: [])
    result = test_prepare_qc.main()
    printed = capsys.readouterr().out
    assert result == 1
    assert "[FAIL] 1-class  near-empty image is rejected" in printed
    assert "expected a rejection, got []" in printed
