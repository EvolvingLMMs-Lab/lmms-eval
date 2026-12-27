import importlib.util
import zipfile
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "tools" / "get_split_zip.py"
SPEC = importlib.util.spec_from_file_location("get_split_zip", MODULE_PATH)
get_split_zip = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(get_split_zip)


@pytest.mark.parametrize(
    "size_str, expected",
    [
        ("1024", 1024),
        ("500B", 500),
        ("2KB", 2 * 1024),
        ("500MB", 500 * 1024**2),
        ("5GB", 5 * 1024**3),
        ("1.5gb", 3 * 1024**3 // 2),
        ("1 TB", 1024**4),
    ],
)
def test_parse_size(size_str: str, expected: int) -> None:
    assert get_split_zip.parse_size(size_str) == expected


@pytest.mark.parametrize("extra_args, parts", [([], 1), (["--max-size", "2KB"], 2)])
def test_cli_splits_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_args: list[str], parts: int) -> None:
    source = tmp_path / "dataset.zip"
    files = {f"{i}.bin": bytes([i]) * 1024 for i in range(4)}
    with zipfile.ZipFile(source, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)

    output_dir = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["get_split_zip.py", str(source), str(output_dir), *extra_args])
    get_split_zip.main()

    written = sorted(output_dir.iterdir())
    assert len(written) == parts
    restored = {}
    for path in written:
        with zipfile.ZipFile(path) as archive:
            restored.update({name: archive.read(name) for name in archive.namelist()})
    assert restored == files
