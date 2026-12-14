"""UI checks that can run without downloaded indexes or models."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_empty_question():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
    app.text_input[0].set_value("   ")
    app.button[0].click().run()
    assert not app.exception
    assert app.warning[0].value == "Enter a question first."
    app.selectbox[0].select("ivfpq").run()
    assert not app.exception
    assert [toggle.label for toggle in app.toggle] == ["Exact rescoring", "Cross-encoder"]
