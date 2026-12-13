"""The CNN baseline end to end: split into symbols -> classify each -> rebuild LaTeX.

    from src.baseline.pipeline import CNNBaseline
    baseline = CNNBaseline("checkpoints/cnn_baseline.pth")
    result = baseline.recognize_photo("photo.jpg")     # same preprocessing as every other model
    result["latex"], result["tokens"], result["symbols"]

The photo goes through ``src.app.preprocess.preprocess_photo`` unchanged, so the
baseline sees exactly the image our encoder-decoder and Qwen see.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch

from src.baseline.classifier import class_log_prior, classify_crops, load_classifier
from src.baseline.layout import parse
from src.baseline.segment import Symbol, segment
from src.baseline.symbols import DEFAULT_HEIGHT
from src.data.tokenizer import LatexTokenizer


VOCAB = Path(__file__).resolve().parents[2] / "configs" / "vocab.json"
PRIOR_WEIGHT = 0.8   # chosen on the synthetic dev set (src.baseline.synth), never on the photos


class CNNBaseline:
    def __init__(self, checkpoint: Union[str, Path], device: Optional[Union[str, torch.device]] = None,
                 prior_weight: float = PRIOR_WEIGHT, vocab_path: Union[str, Path] = VOCAB):
        if device is None:
            from src.app.infer import pick_device
            device = pick_device()
        self.device = torch.device(device)
        self.model, self.classes, self.checkpoint = load_classifier(checkpoint, self.device)
        self.prior_weight = prior_weight
        self.log_prior = class_log_prior(self.classes, vocab_path) if prior_weight else None

    def classify(self, crops: List[np.ndarray]) -> List[List[tuple]]:
        return classify_crops(self.model, crops, self.classes, device=self.device,
                              log_prior=self.log_prior, prior_weight=self.prior_weight)

    def recognize_image(self, image: Union[np.ndarray, torch.Tensor]) -> Dict:
        """A preprocessed image (float [H, W] or [1, H, W], 1.0 = paper) -> result dict."""
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        image = np.asarray(image, dtype=np.float32)
        if image.ndim == 3:
            image = image[0]
        pen = image.shape[0] / 40   # the preprocessing pen is H/40 px
        syms: List[Symbol] = segment(image, self.classify, pen=pen)
        tokens = parse(syms, pen=pen)
        return {
            "latex": LatexTokenizer.detokenize(tokens),
            "tokens": tokens,
            "symbols": [{"label": s.label, "prob": round(s.prob, 4),
                         "box": [int(s.x0), int(s.y0), int(s.x1), int(s.y1)]} for s in syms],
        }

    def recognize_photo(self, path: Union[str, Path], height: int = DEFAULT_HEIGHT) -> Dict:
        from src.app.preprocess import preprocess_photo
        pre = preprocess_photo(path, height=height)
        result = self.recognize_image(pre.image)
        result["preprocessed"] = pre
        return result
