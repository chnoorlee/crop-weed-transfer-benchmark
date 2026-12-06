"""Fail-closed provenance checks for the periodic-row development pilot."""

from cropandweed_transfer_common import digest, read_json


CANDIDATE = "sam_periodic_row_adapter"
MANIFEST_SHA = "217983c5a63959995b7095cb8f0260601ff9e6b32baf94c79a69b2c4a00874f0"
SAM_SHA = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
REFERENCE_RESULT_SHA = "3f98d8ec11d51aa7d0d5a938d9737cab3988c9d7c003024bb44165bb4b19256d"
REFERENCE_CONFIG_SHA = "f9c31a5327872f35dada0d0dc1810ab2db3b4d4117829ee81b4770e05f070666"
REFERENCE_INITIALIZATION_SHA = "5f269c327284bf45aae12102153debe5f8c3a3c30286f7384608b99c26beb110"
REFERENCE_MIOU = 0.832168212963469
MIOU_MARGIN = 0.01
MIOU_THRESHOLD = REFERENCE_MIOU + MIOU_MARGIN
DECODER_SHA = "d6fc656386f156311adfadee1f019b67c2582c1469d9a581eea74c96cba9283f"
ADAPTER_PARAMETERS = 1789056
FAA_MACS_AT_512 = 128969834496
ATTEMPTED_UPDATES = 21090


def validate_recipe(config):
    expected = {
        "dataset": "phenobench", "model": CANDIDATE, "seed": 0, "epochs": 30,
        "batch_size": 2, "long_side": 512, "learning_rate": 0.0003,
        "weight_decay": 0.0001, "optimizer": "AdamW", "loss": "unweighted CE",
        "boundary": None, "train_size": 1407, "eval_size": 772, "eval_split": "val",
        "manifest_sha256": MANIFEST_SHA, "pretraining": "official SAM ViT-B",
        "schedule": "per-step polynomial, exponent 0.9",
        "augmentations": "horizontal/vertical flips p=0.5",
        "selection": "final epoch, fixed budget; no held-out checkpoint selection",
        "adapter_after_blocks_zero_based": [0, 2, 4, 6, 8, 10],
        "decoder": "single final ViT grid, two upsampling stages, width 256",
        "sam_geometry": "interpolated absolute positions; no padding to 1024",
        "frozen_sam_backbone": True, "gradient_checkpointing": True,
    }
    if config.get("training_only", False):
        raise ValueError("The candidate protocol requires final held-out evaluation")
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Candidate recipe differs from its frozen protocol: {key}")


def _validate_reference(reference_run):
    result_path = reference_run / "result.json"
    config_path = reference_run / "config.json"
    initialization_path = reference_run / "initialization.json"
    if (digest(result_path) != REFERENCE_RESULT_SHA
            or digest(config_path) != REFERENCE_CONFIG_SHA
            or digest(initialization_path) != REFERENCE_INITIALIZATION_SHA):
        raise ValueError("The frozen MLP comparison artifacts changed")
    result, config, initialization = (read_json(result_path), read_json(config_path),
                                      read_json(initialization_path))
    if (result["status"] != "completed" or result["model"] != "sam_mlp_adapter"
            or result["seed"] != 0 or result["metrics"]["mIoU"] != REFERENCE_MIOU
            or result["config_sha256"] != REFERENCE_CONFIG_SHA
            or config["manifest_sha256"] != MANIFEST_SHA
            or config["sam_checkpoint_sha256"] != SAM_SHA
            or initialization["decoder_state_sha256"] != DECODER_SHA
            or not initialization["reference_decoder_exact_match"]):
        raise ValueError("The MLP comparison record does not match the frozen pilot reference")
    return result, config, initialization


def candidate_provenance(config, reference_run, protocol_path, validation_path, code_root):
    validate_recipe(config)
    reference_run = reference_run.resolve()
    protocol_path = protocol_path.resolve()
    validation_path = validation_path.resolve()
    result, _, _ = _validate_reference(reference_run)
    validation = read_json(validation_path)
    if (validation["status"] != "passed" or validation["accuracy_evaluated"]
            or validation["gpu_timing_evaluated"]
            or validation["protocol_sha256"] != digest(protocol_path)
            or validation["sam_checkpoint_sha256"] != SAM_SHA
            or validation["reference_result_sha256"] != REFERENCE_RESULT_SHA
            or validation["reference_config_sha256"] != REFERENCE_CONFIG_SHA
            or validation["reference_initialization_sha256"] != REFERENCE_INITIALIZATION_SHA
            or validation["decoder_state_sha256"] != DECODER_SHA
            or validation["candidate_adapter_parameters"] != ADAPTER_PARAMETERS
            or not validation["decoder_initialization_exact_match"]
            or not validation["random_streams_preserved"]
            or not validation["frozen_backbone_without_gradients"]
            or validation["complexity"]["counted_projection_filter_products"] >= FAA_MACS_AT_512
            or config["sam_checkpoint_sha256"] != validation["sam_checkpoint_sha256"]):
        raise ValueError("Candidate integration evidence is absent, changed, or failed")
    for relative, expected in validation["source_sha256"].items():
        if digest(code_root / relative) != expected or config["source_sha256"][relative] != expected:
            raise ValueError(f"Validated candidate implementation changed: {relative}")
    return {
        "status": "development_candidate; not a validated contribution",
        "protocol_sha256": validation["protocol_sha256"],
        "integration_validation_sha256": digest(validation_path),
        "reference_run": str(reference_run),
        "reference_result_sha256": REFERENCE_RESULT_SHA,
        "reference_mIoU": result["metrics"]["mIoU"],
        "required_margin": MIOU_MARGIN,
        "mIoU_threshold": MIOU_THRESHOLD,
        "decision_rule": "all conjuncts required; failure stops this candidate",
        "required_attempted_updates": ATTEMPTED_UPDATES,
        "required_amp_skipped_updates": 0,
        "required_exact_checkpoint_replay": True,
        "faa_counted_MACs_at_512": FAA_MACS_AT_512,
        "candidate_complexity": validation["complexity"],
        "initial_model_state_sha256": validation["candidate_initial_model_state_sha256"],
        "initial_decoder_state_sha256": DECODER_SHA,
        "adapter_parameters": ADAPTER_PARAMETERS,
        "hidden_dim": 192,
        "spectral_route": "detached FP32 rfft2 dominant normal and half-period",
        "directions": ["normal-x", "normal-y", "normal-diagonal-positive",
                       "normal-diagonal-negative"],
        "max_dilation": 4,
        "auxiliary_boundary_loss": False,
        "target_data_used": False,
    }


def verify_initialization(model, config):
    from model.public_distillation import state_digest

    record = config["candidate"]
    full_hash, decoder_hash = state_digest(model), state_digest(model.decoder)
    parameters = sum(parameter.numel() for adapter in model.adapter_map.values()
                     for parameter in adapter.parameters())
    if (full_hash != record["initial_model_state_sha256"]
            or decoder_hash != record["initial_decoder_state_sha256"]
            or parameters != record["adapter_parameters"]):
        raise ValueError("Candidate initialization or parameter budget differs from validation")
    return {"model_state_sha256": full_hash, "decoder_state_sha256": decoder_hash,
            "adapter_parameters": parameters, "seed": config["seed"],
            "scope": "model tensors before the first optimizer update",
            "reference_decoder_exact_match": True,
            "reference_result_sha256": record["reference_result_sha256"]}

