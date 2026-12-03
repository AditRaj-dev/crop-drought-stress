"""Two-stage inference (blueprint section 12). Thresholds are placeholders: tune them on validation data."""
import torch
from PIL import Image

from src.models import build_model
from src.transforms import eval_tf, load_image

AGRI_REJECT = 0.30   # below this agricultural probability: reject
AGRI_ACCEPT = 0.70   # between reject and accept: uncertain
DROUGHT_MIN_CONF = 0.55
NOTICE = "Visual stress estimate, not a confirmed drought measurement."


class Stage:
    def __init__(self, path, device):
        c = torch.load(path, map_location=device)
        self.model, _, _ = build_model(c["arch"], len(c["classes"]), pretrained=False)
        self.model.load_state_dict(c["state_dict"])
        self.model.to(device).eval()
        self.classes, self.tf, self.t, self.device = c["classes"], eval_tf(c["size"]), c.get("temperature", 1.0), device

    @torch.no_grad()
    def probs(self, img):
        x = self.tf(img).unsqueeze(0).to(self.device)
        p = torch.softmax(self.model(x) / self.t, dim=1)[0].tolist()
        return dict(zip(self.classes, p))


class Pipeline:
    def __init__(self, stage1_ckpt, stage2_ckpt, device=None):
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.filter = Stage(stage1_ckpt, device)
        self.drought = Stage(stage2_ckpt, device)

    def predict(self, file):
        try:
            img = file if isinstance(file, Image.Image) else load_image(file)
        except Exception:
            return {"status": "rejected", "reason": "File is not a readable image."}

        agri = self.filter.probs(img)
        score = agri["agricultural"]
        if score < AGRI_REJECT:
            return {"status": "rejected", "reason": "Image does not appear to show an agricultural scene.",
                    "agricultural_probability": score}
        if score < AGRI_ACCEPT:
            return {"status": "uncertain", "reason": "Please upload a clearer agricultural field image.",
                    "agricultural_probability": score}

        probs = self.drought.probs(img)
        cls = max(probs, key=probs.get)
        if probs[cls] < DROUGHT_MIN_CONF:
            return {"status": "uncertain", "reason": "Visible crop condition is ambiguous; needs expert review.",
                    "probabilities": probs, "agricultural_probability": score}
        return {"status": "success", "class": cls, "confidence": probs[cls], "probabilities": probs,
                "agricultural_probability": score, "notice": NOTICE}
