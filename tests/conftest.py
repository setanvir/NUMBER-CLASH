import os
import tempfile
from pathlib import Path

TEST_TMP = Path(tempfile.mkdtemp(prefix="number_clash_test_"))
os.environ["DATABASE_URL"] = f"sqlite:///{(TEST_TMP / 'test.db').as_posix()}"
os.environ["MODEL_DIR"] = str(TEST_TMP / "models")
