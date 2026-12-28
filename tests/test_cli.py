import pytest

from research_auditor.cli import main


def test_check_exit_code_says_pass_or_fail(capsys):
    assert main(["check", "g_A is 1.25", "g_A = 1.246(28)"]) == 0
    assert main(["check", "g_A = 1.246(11)", "g_A = 1.246(28)"]) == 1
    assert "different uncertainty" in capsys.readouterr().out


def test_compare(capsys):
    assert main(["compare", "41.9(8.1) MeV", "61(6) MeV"]) == 0
    assert "1.9σ" in capsys.readouterr().out
    assert main(["compare", "1.2(1) fm", "1.2(1) GeV"]) == 2


def test_check_reads_a_file(tmp_path):
    src = tmp_path / "p.txt"
    src.write_text("a = 0.0888(8) fm")
    assert main(["check", "The spacing is 0.0888(8) fm.", f"@{src}"]) == 0


def test_export_refuses_a_folder_with_files_in_it(tmp_path):
    (tmp_path / "mine.txt").write_text("keep")
    assert main(["export", str(tmp_path)]) == 2 and (tmp_path / "mine.txt").exists()


def test_version():
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
