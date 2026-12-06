"""Official Transformers SegFormer-B0 with strictly loaded MiT initialization."""

import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import SegformerConfig, SegformerForSemanticSegmentation


MIT_REPOSITORY = "nvidia/mit-b0"
MIT_REVISION = "80983a413c30d36a39c20203974ae7807835e2b4"
MIT_FILES = {
    "pytorch_model.bin": "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc",
    "config.json": "e2378ac7c7a6981d6bdd1d9ccf29b611264c382afce89c561f39c9291164ff91",
    "preprocessor_config.json": "d96ab2cb112985c19d5ea32f1d1f2369104fc78b1379f5ce26e33ca8646202a7",
    "README.md": "70dd05617d227fea8bab2dba202dbccd2a250fbb8279798b9005eb231c87556e",
}
MIT_ARCHITECTURE = {
    "attention_probs_dropout_prob": 0.0,
    "classifier_dropout_prob": 0.1,
    "decoder_hidden_size": 256,
    "depths": [2, 2, 2, 2],
    "drop_path_rate": 0.1,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.0,
    "hidden_sizes": [32, 64, 160, 256],
    "layer_norm_eps": 1e-6,
    "mlp_ratios": [4, 4, 4, 4],
    "num_attention_heads": [1, 2, 5, 8],
    "num_channels": 3,
    "num_encoder_blocks": 4,
    "patch_sizes": [7, 3, 3, 3],
    "sr_ratios": [8, 4, 2, 1],
    "strides": [4, 2, 2, 2],
}


def segmentation_config():
    return SegformerConfig(
        **MIT_ARCHITECTURE, reshape_last_stage=True, semantic_loss_ignore_index=255,
        id2label={0: "background", 1: "crop", 2: "weed"},
        label2id={"background": 0, "crop": 1, "weed": 2})


def pretraining_provenance(directory):
    if directory is None:
        raise ValueError("SegFormer pretraining requires an explicit local MiT directory")
    directory = Path(directory)
    for filename, expected in MIT_FILES.items():
        with (directory / filename).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"MiT artifact hash mismatch: {filename}")
    official_config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if any(official_config[key] != value for key, value in MIT_ARCHITECTURE.items()):
        raise ValueError("Official MiT configuration differs from the fixed B0 architecture")
    return {"repository": MIT_REPOSITORY, "revision": MIT_REVISION,
            "files_sha256": dict(MIT_FILES), "transformers_version": transformers.__version__,
            "model_config": segmentation_config().to_dict(),
            "initialization": "strict ImageNet-1k encoder load; random three-class segmentation head",
            "label_reduction": False}


def load_classification_encoder(model, state):
    """Discard only the 1000-class head; reject all missing/extra encoder keys."""
    extras = {key for key in state if not key.startswith("segformer.")}
    if extras != {"classifier.weight", "classifier.bias"}:
        raise ValueError("MiT checkpoint must contain only encoder and classification head")
    if state["classifier.weight"].shape != (1000, 256) or state["classifier.bias"].shape != (1000,):
        raise ValueError("MiT ImageNet classification head has unexpected dimensions")
    encoder = {key.removeprefix("segformer."): value for key, value in state.items()
               if key.startswith("segformer.")}
    model.segformer.load_state_dict(encoder, strict=True)


def build_segformer_b0(pretrained=True, directory=None):
    if pretrained:
        pretraining_provenance(directory)
    model = SegformerForSemanticSegmentation(segmentation_config())
    if pretrained:
        state = torch.load(Path(directory) / "pytorch_model.bin", map_location="cpu", weights_only=True)
        load_classification_encoder(model, state)
    return model
