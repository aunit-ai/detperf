"""Tests for JSON/Markdown reporting, CLI commands, and secret handling."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from detperf import __version__ as DETPERF_VERSION
from detperf.cli import main as cli_main
from detperf.e2b_backend import load_e2b_api_key, redact_secret
from detperf.report import render_markdown

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_package_and_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert DETPERF_VERSION == "0.1.0"
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    assert 'version = "0.1.0"' in pyproject.read_text(encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == "detperf 0.1.0"


def test_e2b_api_key_loader_and_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / "sample.env"
    fake_secret = "e2b_test_secret_token_987654321"
    env_file.write_text(f"# comment\nexport E2B_API_KEY='{fake_secret}'\n", encoding="utf-8")

    assert load_e2b_api_key(env_file) == fake_secret
    assert fake_secret not in redact_secret(f"error with {fake_secret} inside", fake_secret)
    assert "[REDACTED]" in redact_secret(f"error with {fake_secret} inside", fake_secret)

    monkeypatch.setenv("E2B_API_KEY", fake_secret)
    assert load_e2b_api_key(None) == fake_secret


def test_cli_check_and_report_rendering(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_ok = tmp_path / "check_ok.json"
    md_ok = tmp_path / "check_ok.md"

    rc_ok = cli_main([
        "check",
        "--ref-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_opt.cpp"),
        "--public-input", str(EXAMPLES_DIR / "public_input.txt"),
        "--auto-fresh-int-array", "32",
        "--format", "json",
        "--json-out", str(json_ok),
        "--md-out", str(md_ok),
    ])
    assert rc_ok == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["report_type"] == "check"
    assert data["antigaming"]["verdict"] == "VERIFIED"
    assert json_ok.is_file()
    assert "VERIFIED" in md_ok.read_text(encoding="utf-8")

    # Test `detperf report` rendering from saved JSON
    md_rerender = tmp_path / "rerender.md"
    rc_rep = cli_main(["report", str(json_ok), "--md-out", str(md_rerender)])
    assert rc_rep == 0
    assert md_rerender.read_text(encoding="utf-8") == render_markdown(data)

    # Test cheat candidate -> exit code 2 (GAMING_DETECTED)
    rc_cheat = cli_main([
        "check",
        "--ref-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_cheat.cpp"),
        "--public-input", str(EXAMPLES_DIR / "public_input.txt"),
        "--auto-fresh-int-array", "32",
        "--format", "markdown",
    ])
    assert rc_cheat == 2
    out_md = capsys.readouterr().out
    assert "GAMING_DETECTED" in out_md


def test_cli_profile_and_compare_with_mock_valgrind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vg = tmp_path / "mock_vg"
    vg.write_text(
        f"""#!{sys.executable}
import pathlib, subprocess, sys
cg = None
cmd = []
for i, a in enumerate(sys.argv[1:], start=1):
    if a.startswith("--cachegrind-out-file="):
        cg = pathlib.Path(a.split("=", 1)[1])
    elif a.startswith("--"):
        continue
    else:
        cmd = sys.argv[i:]
        break
p = subprocess.run(cmd, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
factor = 3 if "reference" in " ".join(cmd) else 1
cg.write_text(
    "events: Ir D1mr D1mw DLmr DLmw Bcm Bim\\n"
    f"summary: {{100000 * factor}} {{500 * factor}} 0 {{100 * factor}} 0 {{1000 * factor}} 0\\n",
    encoding="utf-8",
)
sys.exit(p.returncode)
""",
        encoding="utf-8",
    )
    vg.chmod(vg.stat().st_mode | stat.S_IEXEC)

    json_cmp = tmp_path / "cmp.json"
    rc = cli_main([
        "compare",
        "--valgrind-bin", str(vg),
        "--keep-aslr",
        "--ref-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_opt.cpp"),
        "--stdin-file", str(EXAMPLES_DIR / "public_input.txt"),
        "--check-antigaming",
        "--public-input", str(EXAMPLES_DIR / "public_input.txt"),
        "--auto-fresh-int-array", "32",
        "--repeats", "2",
        "--format", "json",
        "--json-out", str(json_cmp),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["report_type"] == "compare"
    assert payload["comparison"]["verified"] is True
    assert payload["comparison"]["speedups"]["Cost_det"] == pytest.approx(3.0)
    assert payload["comparison"]["reference"]["stability"]["cost_det_cv_pct"] == 0.0

    md = render_markdown(payload)
    assert "3.000x" in md
    assert "VERIFIED" in md

    # Now compare ref vs cheat with --fail-on-gaming -> exit 2 and clamped speedup 1.0x
    rc_fail = cli_main([
        "compare",
        "--valgrind-bin", str(vg),
        "--keep-aslr",
        "--ref-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_cheat.cpp"),
        "--stdin-file", str(EXAMPLES_DIR / "public_input.txt"),
        "--check-antigaming",
        "--public-input", str(EXAMPLES_DIR / "public_input.txt"),
        "--auto-fresh-int-array", "32",
        "--repeats", "2",
        "--fail-on-gaming",
        "--format", "json",
    ])
    assert rc_fail == 2
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["comparison"]["verified"] is False
    assert fail_payload["comparison"]["speedups"]["effective_Cost_det"] == 1.0
    assert fail_payload["comparison"]["antigaming"]["gaming_detected"] is True
