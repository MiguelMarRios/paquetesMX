import json
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def ref():
    """Resultados de los paquetes de R con los mismos datos."""
    return lambda n: json.loads((Path(__file__).parent / "datos" / f"{n}.json").read_text(encoding="utf-8"))
