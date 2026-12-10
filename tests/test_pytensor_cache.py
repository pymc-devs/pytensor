import sys
from pathlib import Path

import pytest

from pytensor import config
from pytensor.bin.pytensor_cache import main, remove_extra_caches
from pytensor.link.utils import write_generated_src


def test_remove_extra_caches(tmp_path):
    for name in ("numba", "compiledir_keep"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "file").write_text("x")
    src_dir = tmp_path / "src"

    with config.change_flags(generated_src_dir=str(src_dir)):
        generated = Path(write_generated_src("def one():\n    return 1\n"))
        other = src_dir / "other.py"
        other.write_text("x")

        remove_extra_caches(tmp_path)

        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "compiledir_keep",
            "src",
        ]
        assert not generated.exists()
        assert other.exists()


@pytest.mark.parametrize(
    "args, command",
    [
        (["-h"], "pytensor-cache"),
        (["--help"], "pytensor-cache"),
        (["help"], "pytensor-cache"),
        (["clear", "-h"], "pytensor-cache clear"),
        (["basecompiledir", "--help"], "pytensor-cache basecompiledir"),
        (["basecompiledir", "purge", "-h"], "pytensor-cache basecompiledir purge"),
    ],
)
def test_cli_help(monkeypatch, capsys, args, command):
    monkeypatch.setattr(sys, "argv", ["pytensor-cache", *args])

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.startswith(f"usage: {command} [-h]")


@pytest.mark.parametrize(
    "args, message",
    [
        (["bogus"], "invalid choice"),
        (["basecompiledir", "bogus"], "invalid choice"),
        (["clear", "extra"], "unrecognized arguments"),
    ],
)
def test_cli_error(monkeypatch, capsys, args, message):
    monkeypatch.setattr(sys, "argv", ["pytensor-cache", *args])

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err
    assert args[-1] in captured.err


@pytest.mark.parametrize(
    "args, directory", [([], "compiledir"), (["basecompiledir"], "base")]
)
def test_cli_path(monkeypatch, capsys, tmp_path, args, directory):
    monkeypatch.setattr(sys, "argv", ["pytensor-cache", *args])
    monkeypatch.setattr(type(config), "compiledir", tmp_path / "compiledir")
    monkeypatch.setattr(type(config), "base_compiledir", tmp_path / "base")

    assert main() is None

    captured = capsys.readouterr()
    assert captured.out == f"{tmp_path / directory}\n"
    assert captured.err == ""
