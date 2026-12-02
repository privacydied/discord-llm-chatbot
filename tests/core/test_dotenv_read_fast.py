"""Fast dotenv reads keep interpolation semantics [PA]."""

from pathlib import Path

from bot.config_reload import _read_dotenv_values


def test_plain_values(tmp_path: Path) -> None:
    path = tmp_path / "plain.env"
    path.write_text("A=one\nB=two\n", encoding="utf-8")
    assert _read_dotenv_values(path) == {"A": "one", "B": "two"}


def test_interpolated_values(tmp_path: Path) -> None:
    path = tmp_path / "interp.env"
    path.write_text("A=one\nB=${A}/two\n", encoding="utf-8")
    values = _read_dotenv_values(path)
    assert values["A"] == "one"
    assert values["B"].endswith("one/two")
