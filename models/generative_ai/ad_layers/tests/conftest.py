import pytest

from models.generative_ai.ad_layers import typeset


@pytest.fixture(autouse=True)
def quick_type_measure(monkeypatch):
    """브라우저 없이 글자 폭을 어림합니다. 실제 폭은 광고를 만들 때 브라우저가 잽니다."""
    monkeypatch.setattr(typeset, "measure", lambda texts: [
        0.95 * len(text.replace(" ", "")) + 0.3 * text.count(" ") for text, *_ in texts])
