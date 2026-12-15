"""Exercise the Streamlit script with a tiny catalog and no network requests."""

from streamlit.testing.v1 import AppTest

from bookwise import artifacts, config


def app_with_model(monkeypatch, model, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(artifacts, "fingerprint", lambda: str(tmp_path))
    monkeypatch.setattr(artifacts, "get_model", lambda key: model)
    return AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=12)


def test_search_controls_and_empty_states(model, monkeypatch, tmp_path):
    app = app_with_model(monkeypatch, model, tmp_path).run()
    assert not app.exception
    app.button[0].click().run()
    assert "Type a title" in app.info[0].value
    app.text_input[0].set_value("xyznever")
    app.button[0].click().run()
    assert "No titles" in app.info[0].value
    app.text_input[0].set_value("Eva Lee")
    app.button[0].click().run()
    assert not app.exception and len(app.selectbox) == 4
    assert app.selectbox[3].label == "Edition"
    assert "ISBN 001" in app.selectbox[3].options[1]
    app.selectbox[3].select(1).run()
    assert app.selectbox[3].value == 1
    assert len(app.selectbox[0].options) == 2
    for name in config.MODES:
        app.selectbox[1].select(name).run()
        assert not app.exception
    app.selectbox[2].select(4).run()
    assert app.selectbox[2].value == 4
    app.text_input[0].set_value("Detached")
    app.button[0].click().run()
    assert app.selectbox[0].value == 6
    assert not app.exception


def test_invalid_link_and_popular_page(model, monkeypatch, tmp_path):
    app = app_with_model(monkeypatch, model, tmp_path)
    app.query_params["book"] = "unknown"
    app.run()
    assert "edition" in app.warning[0].value
    app.query_params["page"] = "popular"
    app.run()
    assert not app.exception and not app.toggle


def test_missing_csv(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=12).run()
    assert not app.exception
    assert "Books.csv" in app.error[0].value
