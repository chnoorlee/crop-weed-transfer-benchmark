"""Pre-training checks for the recorded seed-0 teacher-adaptation controls."""

from cropandweed_transfer_common import digest, read_json


CONTROLS = ("sam_faa_ce", "sam_mlp_adapter")
REFERENCE_SHA = "3194ff74cc5d7be688a6cbae7d5758ed43799eb301fe83798978f57fc5a8cf1b"
PROTOCOL_SHA = "e463615fad25aca1a2312c5c1267a2e8857b11e3894da9df1d9e7120d19e3db7"
MANIFEST_SHA = "217983c5a63959995b7095cb8f0260601ff9e6b32baf94c79a69b2c4a00874f0"
INITIAL_STATES = {
    "sam_faa_ce": "4242eed88a7d75c6dc7fb4bc13bb8ac54f15c7c58cecf1170b50ffa774148bc3",
    "sam_mlp_adapter": "1c66bd57317aa6d5ab52f49c0c39006472450a7f7a38c03c1556d40b7780cd75",
}
DECODER_SHA = "d6fc656386f156311adfadee1f019b67c2582c1469d9a581eea74c96cba9283f"
PARAMETERS = {"sam_faa_ce": 1788684, "sam_mlp_adapter": 1784454}


def validate_recipe(config):
    expected = {"dataset": "phenobench", "seed": 0, "epochs": 30, "batch_size": 2,
                "long_side": 512, "learning_rate": 0.0003, "weight_decay": 0.0001,
                "optimizer": "AdamW", "loss": "unweighted CE", "boundary": None,
                "train_size": 1407, "eval_size": 772, "eval_split": "val",
                "manifest_sha256": MANIFEST_SHA, "pretraining": "official SAM ViT-B",
                "schedule": "per-step polynomial, exponent 0.9",
                "augmentations": "horizontal/vertical flips p=0.5",
                "selection": "final epoch, fixed budget; no held-out checkpoint selection",
                "adapter_after_blocks_zero_based": [0, 2, 4, 6, 8, 10],
                "decoder": "single final ViT grid, two upsampling stages, width 256",
                "sam_geometry": "interpolated absolute positions; no padding to 1024",
                "frozen_sam_backbone": True, "gradient_checkpointing": True}
    if config.get("model") not in CONTROLS or config.get("training_only", False):
        raise ValueError("Expected a full registered teacher-adaptation control")
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Adapter control differs from its recorded recipe: {key}")


def control_provenance(config, reference_dir, protocol_path, code_root):
    validate_recipe(config)
    if reference_dir is None or protocol_path is None:
        raise ValueError("Adapter controls require initialization reference and protocol paths")
    reference_path = reference_dir / "reference_initialization.json"
    validation_path = reference_dir / "validation.json"
    if digest(reference_path) != REFERENCE_SHA or digest(protocol_path) != PROTOCOL_SHA:
        raise ValueError("The pre-training initialization reference or protocol changed")
    reference, validation = read_json(reference_path), read_json(validation_path)
    if (validation["status"] != "passed" or validation["accuracy_evaluated"]
            or validation["reference_record_sha256"] != REFERENCE_SHA
            or not validation["original_faa_initialization_exact_match"]
            or not validation["decoder_initialization_exact_match"]
            or not validation["cpu_rng_preserved"]
            or validation["mlp_initial_model_state_sha256"] != INITIAL_STATES["sam_mlp_adapter"]
            or reference["model_state_sha256"] != INITIAL_STATES["sam_faa_ce"]
            or reference["decoder_state_sha256"] != DECODER_SHA
            or config["sam_checkpoint_sha256"] != reference["sam_checkpoint_sha256"]):
        raise ValueError("Invalid adapter integration or initialization evidence")
    for relative, expected in validation["source_sha256"].items():
        if digest(code_root / relative) != expected or config["source_sha256"][relative] != expected:
            raise ValueError(f"Validated adapter implementation changed: {relative}")
    name = config["model"]
    return {"protocol_sha256": PROTOCOL_SHA, "reference_record_sha256": REFERENCE_SHA,
            "integration_validation_sha256": digest(validation_path),
            "reference_teacher_config_sha256": reference["reference_config_sha256"],
            "initial_model_state_sha256": INITIAL_STATES[name],
            "initial_decoder_state_sha256": DECODER_SHA,
            "adapter_parameters": PARAMETERS[name], "auxiliary_boundary_loss": False,
            "family": "FAA with learned gates" if name == "sam_faa_ce" else "token-wise residual MLP",
            "mlp_hidden_dim": 193 if name == "sam_mlp_adapter" else None,
            "reference_scope": reference["scope"]}


def verify_initialization(model, config):
    from model.public_distillation import state_digest

    record = config["adapter_control"]
    full_hash, decoder_hash = state_digest(model), state_digest(model.decoder)
    parameters = sum(p.numel() for adapter in model.adapter_map.values() for p in adapter.parameters())
    if (full_hash != record["initial_model_state_sha256"]
            or decoder_hash != record["initial_decoder_state_sha256"]
            or parameters != record["adapter_parameters"]):
        raise ValueError("Adapter control initialization or parameter budget differs from the reference")
    return {"model_state_sha256": full_hash, "decoder_state_sha256": decoder_hash,
            "adapter_parameters": parameters, "seed": config["seed"],
            "scope": "model tensors before the first optimizer update",
            "reference_decoder_exact_match": True,
            "reference_record_sha256": record["reference_record_sha256"]}
