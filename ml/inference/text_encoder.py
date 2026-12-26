import torch
import torch.nn.functional as F

from transformers import AutoTokenizer

from ml.inference.engine import ENCODER


class TextEncoder:

    def __init__(self, engine):

        self.engine = engine

        self.tokenizer = AutoTokenizer.from_pretrained(
            ENCODER,
            local_files_only=True
        )

    @torch.inference_mode()
    def encode(self, queries):

        if isinstance(queries, str):
            queries = [queries]

        if not queries:
            raise ValueError("Empty query list")

        cleaned = []

        for query in queries:

            if not isinstance(query, str):
                raise ValueError("Invalid query")

            query = query.strip()

            if not query:
                raise ValueError("Empty search query")

            if len(query) > 500:
                raise ValueError("Search query too long")

            cleaned.append(query)

        inputs = self.tokenizer(
            cleaned,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.engine.device)
            for key, value in inputs.items()
            if key in ("input_ids", "attention_mask")
        }

        outputs = self.engine.encoder.text_model(
            **inputs
        )

        embeddings = self.engine.encoder.text_projection(
            outputs.pooler_output
        )

        embeddings = F.normalize(
            embeddings.float(),
            p=2,
            dim=1
        )

        if not torch.isfinite(embeddings).all():
            raise ValueError("Invalid text embeddings")

        if embeddings.shape != (len(cleaned), 512):
            raise ValueError("Unexpected embedding dimensions")

        return embeddings.cpu().numpy()

    def encode_query(self, query):

        return self.encode([query])[0].tolist()
