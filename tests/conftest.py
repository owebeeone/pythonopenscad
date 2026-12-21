import pytest


@pytest.fixture(autouse=True)
def isolated_output_directory(tmp_path, monkeypatch):
    """Examples may write model files; keep those out of the source tree."""
    monkeypatch.chdir(tmp_path)
