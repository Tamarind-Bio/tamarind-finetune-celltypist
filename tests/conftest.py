import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture(autouse=True)
def fresh_sdk_checkpoint_state():
    """The SDK remembers the checkpoint directories it made in this process; every test starts a new run dir."""
    try:
        from tamarind.finetune import runtime
    except ImportError:
        yield
        return
    runtime._managed.clear()
    runtime._next_index = 0
    yield
