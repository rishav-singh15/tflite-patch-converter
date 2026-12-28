import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_fixtures  # noqa: E402


class Models:
    """Named fixture models on disk, with the tensor index of every activation worth naming."""

    def __init__(self, folder: Path):
        self.folder, self.path, self.tensors = folder, {}, {}
        for name, build in make_fixtures.FIXTURES.items():
            data, self.tensors[name] = build()
            self.path[name] = folder / f"{name}.tflite"
            self.path[name].write_bytes(data)


@pytest.fixture(scope="session")
def models(tmp_path_factory) -> Models:
    return Models(tmp_path_factory.mktemp("models"))
