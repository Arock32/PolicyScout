import os

import pytest
from pathlib import Path

from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.slow
APP = Path(__file__).resolve().parent.parent / "app.py"


def test_secret_from_streamlit_secrets_reaches_environment(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: None)
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.secrets["OPENROUTER_API_KEY"] = "from-streamlit-secrets"
    app.run()
    assert not app.exception
    assert os.environ.get("OPENROUTER_API_KEY") == "from-streamlit-secrets"


def test_existing_environment_key_is_not_overwritten(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-environment")
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.secrets["OPENROUTER_API_KEY"] = "from-streamlit-secrets"
    app.run()
    assert os.environ["OPENROUTER_API_KEY"] == "from-environment"


def test_app_runs_without_any_secrets(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-environment")
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception


def test_app_runs_without_key_or_secrets_file(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
