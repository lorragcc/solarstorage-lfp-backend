"""Fixtures PyTest para isolamento do banco de dados e cliente HTTP."""

import os
import sys
from pathlib import Path
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

TEST_DB_PATH = BACKEND_DIR / "database" / "test_lfp_db.sqlite3"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_PATH}"

from app import app as flask_app  # noqa: E402
from model.prediction import Base, engine  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def setup_test_database():
    """Cria o esquema limpo para a sessão de testes e remove o arquivo ao final."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)
    engine.dispose()
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()


@pytest.fixture
def client():
    """Fornece um cliente HTTP de testes para simular requisições REST."""
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client
