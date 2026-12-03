"""Checks the accept / reject / uncertain decision without real models. Run: python -m pytest tests"""
import io

from PIL import Image

from src.inference import Pipeline


class FakeStage:
    def __init__(self, probs):
        self.p = probs

    def probs(self, img):
        return self.p


def make(agri, drought):
    p = Pipeline.__new__(Pipeline)  # skip checkpoint loading
    p.filter = FakeStage({"agricultural": agri, "non_agricultural": 1 - agri})
    p.drought = FakeStage(drought)
    return p


IMG = Image.new("RGB", (8, 8))
SURE = {"0_no_stress": 0.05, "1_mild": 0.05, "2_moderate": 0.1, "3_severe": 0.8}
UNSURE = {"0_no_stress": 0.3, "1_mild": 0.3, "2_moderate": 0.2, "3_severe": 0.2}


def test_non_farm_rejected():
    assert make(0.1, SURE).predict(IMG)["status"] == "rejected"


def test_borderline_farm_uncertain():
    assert make(0.5, SURE).predict(IMG)["status"] == "uncertain"


def test_confident_drought_success():
    r = make(0.9, SURE).predict(IMG)
    assert r["status"] == "success" and r["class"] == "3_severe"


def test_low_drought_confidence_uncertain():
    assert make(0.9, UNSURE).predict(IMG)["status"] == "uncertain"


def test_unreadable_file_rejected():
    assert make(0.9, SURE).predict(io.BytesIO(b"not an image"))["status"] == "rejected"
