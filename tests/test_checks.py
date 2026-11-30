import pytest

from cityops_harness.checks import check, fail, ok, skip


def test_ok_returns_green_html():
    out = ok("all good")
    assert "all good" in out and "✓" in out


def test_ok_escapes_html():
    assert "<script>" not in ok("<script>x</script>")


def test_fail_raises():
    with pytest.raises(AssertionError, match="broken"):
        fail("broken")


def test_check_dispatch():
    assert "✓" in check(True, "fine")
    with pytest.raises(AssertionError):
        check(False, "not fine")


def test_skip_is_neither_pass_nor_fail():
    out = skip("langfuse off")
    assert "langfuse off" in out and "✓" not in out and "✗" not in out
