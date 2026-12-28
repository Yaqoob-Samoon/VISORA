import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from transformers import CLIPModel, CLIPImageProcessor

from ml.training.models import SceneMLP


ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    ROOT / "artifacts/models/checkpoints/"
    "visora_v2/mlp/best.pt"
)

CLASS_NAMES = ROOT / "artifacts/metrics/class_names.json"

ENCODER = "openai/clip-vit-base-patch32"


class VisoraEngine:

    def __init__(self, *, fusion=False):
        self.fusion = fusion
        self.classifier_dim = 1280 if fusion else 512
        checkpoint_path = CHECKPOINT
        if fusion:
            checkpoint_path = (ROOT / "artifacts/models/checkpoints/"
                               "visora_v3/fusion/mlp/best.pt")

        self.device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.class_names = json.loads(
            CLASS_NAMES.read_text()
        )

        if set(self.class_names) != {
            str(i) for i in range(365)
        }:
            raise ValueError("Invalid class mapping")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        identity = checkpoint["identity"]
        config = identity["config"]

        if fusion:
            import hashlib
            report = ROOT / "artifacts/metrics/v3_final_test/evaluation_identity.json"
            expected = json.loads(report.read_text())
            if (identity["encoder"] != "fusion" or identity["engine_version"] != 3
                    or identity["dataset"] != expected["dataset_fingerprint"]
                    or checkpoint["epoch"] != expected["best_epoch"]
                    or hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
                    != expected["checkpoint_sha256"]):
                raise ValueError("Fusion checkpoint differs from evaluated model")

        if identity.get("smoke"):
            raise ValueError("Synthetic checkpoint rejected")

        if identity["name"] != "mlp":
            raise ValueError("Unexpected model architecture")

        if (
            config["input_dim"] != self.classifier_dim
            or config["num_classes"] != 365
        ):
            raise ValueError("Incompatible model dimensions")

        self.classifier = SceneMLP(
            input_dim=config["input_dim"],
            num_classes=config["num_classes"],
            hidden_layers=config["hidden_layers"],
            dropout=config["dropout"],
            batch_normalization=config["batch_normalization"]
        )

        self.classifier.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.classifier.to(self.device).eval()

        self.processor = CLIPImageProcessor.from_pretrained(
            ENCODER,
            local_files_only=True
        )

        self.encoder = CLIPModel.from_pretrained(
            ENCODER,
            local_files_only=True
        ).to(self.device).eval()

        if fusion:
            from transformers import AutoImageProcessor, AutoModel
            name = "facebook/dinov2-base"
            options = dict(revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415",
                           local_files_only=True)
            self.dino_processor = AutoImageProcessor.from_pretrained(name, **options)
            self.dino = AutoModel.from_pretrained(name, **options).to(self.device).eval()

        self.epoch = checkpoint["epoch"]

        self.validation_f1 = checkpoint[
            "validation_macro_f1"
        ]

    @torch.inference_mode()
    def encode_images(self, images):

        if not images:
            raise ValueError("No images supplied")

        images = [
            image.convert("RGB")
            for image in images
        ]

        inputs = self.processor(
            images=images,
            return_tensors="pt"
        )

        pixels = inputs["pixel_values"].to(
            self.device
        )

        outputs = self.encoder.vision_model(
            pixel_values=pixels
        )

        features = self.encoder.visual_projection(
            outputs.pooler_output
        )

        features = F.normalize(
            features.float(),
            p=2,
            dim=1
        )

        if not torch.isfinite(features).all():
            raise ValueError("Invalid embeddings")

        return features

    @torch.inference_mode()
    def encode_for_analysis(self, images):
        clip = self.encode_images(images)
        if not self.fusion:
            return clip, clip
        pixels = self.dino_processor(
            images=[img.convert("RGB") for img in images], return_tensors="pt"
        )["pixel_values"].to(self.device)
        cls = self.dino(pixel_values=pixels).last_hidden_state[:, 0, :]
        dino = F.normalize(cls.float(), p=2, dim=1)
        if dino.shape != (len(images), 768) or not torch.isfinite(dino).all():
            raise ValueError("Invalid DINO features")
        fused = torch.cat((clip, dino), dim=1) * float(np.float32(1 / np.sqrt(2)))
        return clip, fused

    @torch.inference_mode()
    def classify_embeddings(self, features, top_k=5):

        if not 1 <= top_k <= 365:
            raise ValueError("Invalid top_k")

        if features.ndim != 2 or features.shape[1] != self.classifier_dim:
            raise ValueError(f"Expected {self.classifier_dim}-dimensional classifier inputs")

        features = features.to(
            self.device,
            dtype=torch.float32
        )

        logits = self.classifier(features)

        if not torch.isfinite(logits).all():
            raise ValueError("Invalid classification output")

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        scores, indices = torch.topk(
            probabilities,
            k=top_k,
            dim=1
        )

        scores = scores.cpu().tolist()
        indices = indices.cpu().tolist()

        results = []

        for row_scores, row_indices in zip(
            scores, indices
        ):
            predictions = []

            for rank, (score, index) in enumerate(
                zip(row_scores, row_indices),
                start=1
            ):
                predictions.append({
                    "rank": rank,
                    "class_id": index,
                    "class_name": self.class_names[str(index)],
                    "confidence": float(score)
                })

            results.append(predictions)

        return results

    @torch.inference_mode()
    def analyze_images(self, images, top_k=5):

        features, inputs = self.encode_for_analysis(images)

        predictions = self.classify_embeddings(
            inputs,
            top_k
        )

        return {
            "embeddings": features.cpu().numpy(),
            "predictions": predictions
        }

    def analyze_frame(self, frame):

        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
        ):
            raise ValueError("Invalid OpenCV frame")

        rgb = frame[:, :, ::-1].copy()

        image = Image.fromarray(rgb)

        result = self.analyze_images([image])

        return {
            "embedding": result["embeddings"][0],
            "predictions": result["predictions"][0]
        }
