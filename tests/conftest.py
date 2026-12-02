"""Shared test helpers."""
import importlib.util
import sys
from pathlib import Path

import dotenv
import pytest

ROOT = Path(__file__).resolve().parent.parent

# The developer's .env (LLM keys, OLLAMA_BATCH_SIZE, ...) must never reach a test. main.py and the scripts
# import load_dotenv after this file runs, so they all get this no-op.
dotenv.load_dotenv = lambda *args, **kwargs: False


def quoted(items: list[dict], out):
    """A fake model answer with every result's quote filled in from its comment, as a real model is asked
    to. A quote a test sets itself (e.g. a swapped one) is kept."""
    texts = {i["id"]: i["text"] for i in items}
    results = out.get("results") if isinstance(out, dict) else out
    if isinstance(results, list):
        for r in results:
            if isinstance(r, dict) and r.get("id") in texts:
                r.setdefault("quote", " ".join(texts[r["id"]].split()[:5]))
    return out


def quoted_response(response, items: list[dict]):
    """quoted() for a fake HTTP response (Gemini or Ollama shape); returns a copy, other responses as they are."""
    import copy
    import json

    data = getattr(response, "_data", None)
    if getattr(response, "status_code", None) != 200 or not isinstance(data, dict):
        return response
    data = copy.deepcopy(data)
    try:
        holder, key = ((data["candidates"][0]["content"]["parts"][-1], "text") if "candidates" in data
                       else (data["message"], "content"))
        holder[key] = json.dumps(quoted(items, json.loads(holder[key])))
    except (KeyError, IndexError, TypeError, ValueError):
        return response
    new = copy.copy(response)
    new._data, new.text = data, json.dumps(data)
    return new


def load_script(name: str):
    """Import scripts/<name>.py (scripts/ is not a package)."""
    module_name = f"scripts_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module          # dataclasses look the module up while it is executing
    spec.loader.exec_module(module)
    return module


def make_engine(tmp_path, name: str = "t"):
    """A fresh, empty database for one test: SQLite in tmp_path, or the PostgreSQL database named in
    TEST_DATABASE_URL (all tables dropped and recreated), so the same tests prove both."""
    import os

    from insights import db

    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        engine = db.get_engine(f"sqlite:///{tmp_path}/{name}.db")
    else:
        engine = db.get_engine(url)
        db.metadata.drop_all(engine)
    db.init_db(engine)
    return engine


def engine_url(engine) -> str:
    """The engine's URL as a string for DATABASE_URL (with password, unlike str(url))."""
    return engine.url.render_as_string(hide_password=False)


@pytest.fixture
def engine(tmp_path):
    """An empty database (see make_engine)."""
    return make_engine(tmp_path)


@pytest.fixture
def load(engine, tmp_path):
    """load(name, comments): write a small delivery folder with these comments and load it."""
    from insights.load import load_delivery
    from test_classify import write_delivery

    def _load(name, comments):
        return load_delivery(engine, write_delivery(tmp_path / name, comments))
    return _load
