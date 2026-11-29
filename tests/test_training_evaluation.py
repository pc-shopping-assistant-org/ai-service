import json

import pytest
from test_training_dataset import dataset, sample

from ai_service.training.dataset import DatasetSplit, load_dataset
from ai_service.training.evaluation import EvaluationRun, evaluate_responses
from ai_service.training.export import build_example


def run_config():
    # Test-only metadata, not an actual model baseline.
    return EvaluationRun(
        model_id="scripted-test",
        model_revision="fixture-v1",
        code_revision="test-only",
        decoding={"temperature": 0},
    )


def response_for(loaded, index=0):
    record = loaded.samples[index]
    example = build_example(record, loaded.snapshots[record.snapshot_id])
    return {
        "sample_id": record.sample_id,
        "request_hash": example["request_hash"],
        "response": example["target"],
        "latency_ms": 12,
    }


def reviewed(**changes):
    return sample(
        split="validation", review_status="APPROVED", reviewed_by="reviewer", **changes
    )


def test_evaluation_keeps_missing_and_invalid_in_denominator(tmp_path):
    loaded = load_dataset(
        dataset(
            tmp_path,
            [reviewed(sample_id=f"s-{i}", scenario_id=f"family-{i}") for i in range(3)],
        ),
        require_approved=True,
    )
    valid = response_for(loaded)
    invalid = response_for(loaded, 1)
    # JSON CALL_TOOL is a schema-valid decision but invalid provider protocol.
    invalid["response"] = {
        "role": "assistant",
        "content": loaded.samples[1].target.model_dump_json(),
    }
    report = evaluate_responses(loaded, [valid, invalid], run_config())
    assert report["total"] == 3
    assert report["raw_contract_valid"] == 1 and report["validated"] == 1
    assert [row["status"] for row in report["cases"]] == ["PASS", "FAIL", "MISSING"]
    assert report["semantic_review"] == "REQUIRED"


def test_alternate_allowed_action_is_not_marked_wrong_only_for_gold_mismatch(tmp_path):
    loaded = load_dataset(dataset(tmp_path, [reviewed()]), require_approved=True)
    output = response_for(loaded)
    output["response"] = {
        "role": "assistant",
        "content": "Bạn đang dùng hệ điều hành nào?",
    }
    report = evaluate_responses(loaded, [output], run_config())
    assert report["validated"] == 1
    assert report["cases"][0]["matches_authored_target"] is False
    # Whether clarification is necessary is a reviewer task, not PASS semantics.
    assert report["semantic_review"] == "REQUIRED"


@pytest.mark.parametrize(
    "change,code",
    [
        ({"request_hash": "0" * 64}, "REQUEST_HASH_MISMATCH"),
        ({"sample_id": "not-in-dataset"}, "UNKNOWN_PREDICTION"),
    ],
)
def test_captured_response_must_bind_exact_case_and_prompt(tmp_path, change, code):
    loaded = load_dataset(dataset(tmp_path, [reviewed()]), require_approved=True)
    with pytest.raises(ValueError, match=code):
        evaluate_responses(loaded, [{**response_for(loaded), **change}], run_config())


def test_duplicate_predictions_are_not_silently_selected(tmp_path):
    loaded = load_dataset(dataset(tmp_path, [reviewed()]), require_approved=True)
    output = response_for(loaded)
    with pytest.raises(ValueError, match="DUPLICATE_PREDICTION"):
        evaluate_responses(loaded, [output, output], run_config())


@pytest.mark.parametrize("mode", ["multiple", "malformed_arguments", "mixed"])
def test_invalid_native_tool_protocol_is_not_scored_as_valid(tmp_path, mode):
    loaded = load_dataset(dataset(tmp_path, [reviewed()]), require_approved=True)
    output = response_for(loaded)
    if mode == "multiple":
        output["response"]["tool_calls"].append(output["response"]["tool_calls"][0])
    elif mode == "malformed_arguments":
        output["response"]["tool_calls"][0]["function"]["arguments"] = "{broken"
    else:
        output["response"]["content"] = json.dumps(
            {
                "schema_version": 2,
                "action": {
                    "kind": "ASK_CLARIFICATION",
                    "question": "Hệ điều hành nào?",
                    "missing_fields": ["operating_system"],
                },
            }
        )
    report = evaluate_responses(loaded, [output], run_config())
    assert report["raw_contract_valid"] == 0 and report["validated"] == 0


def test_schema_valid_but_disallowed_build_fails_policy_validation(tmp_path):
    loaded = load_dataset(dataset(tmp_path, [reviewed()]), require_approved=True)
    output = response_for(loaded)
    output["response"]["tool_calls"][0]["function"].update(
        name="build_pc", arguments="{}"
    )
    report = evaluate_responses(loaded, [output], run_config())
    assert report["raw_contract_valid"] == 1 and report["validated"] == 0
    assert report["cases"][0]["error"] == "TARGET_TOOL_NOT_ALLOWED"


def test_test_holdout_is_not_evaluated_by_default(tmp_path):
    loaded = load_dataset(
        dataset(
            tmp_path,
            [
                reviewed(),
                sample(
                    sample_id="test-1",
                    scenario_id="test-family",
                    split="test",
                    review_status="APPROVED",
                    reviewed_by="reviewer",
                ),
            ],
        ),
        require_approved=True,
    )
    assert evaluate_responses(loaded, [], run_config())["total"] == 1
    held_out = evaluate_responses(loaded, [], run_config(), split=DatasetSplit.TEST)
    assert held_out["total"] == 1 and held_out["split"] == "test"


def test_requirement_wrong_amount_is_parsed_but_fails_source_validation(tmp_path):
    record = reviewed(
        task="REQUIREMENT_EXTRACTION",
        message="RAM 32GB",
        target={
            "items": [
                {
                    "subject": "RAM",
                    "predicate": "capacity",
                    "start": 0,
                    "end": 8,
                    "value": {"kind": "QUANTITY", "amount": 32, "unit": "GB"},
                }
            ]
        },
    )
    loaded = load_dataset(dataset(tmp_path, [record]), require_approved=True)
    output = response_for(loaded)
    output["response"]["content"] = output["response"]["content"].replace(
        '"amount":32', '"amount":64'
    )
    report = evaluate_responses(loaded, [output], run_config())
    assert report["raw_contract_valid"] == 1 and report["validated"] == 0
    assert "QUANTITY" in report["cases"][0]["error"]


def test_cli_export_and_captured_response_report(tmp_path, monkeypatch, capsys):
    from ai_service.training.evaluation import main as evaluate_main
    from ai_service.training.export import main as export_main

    source = dataset(tmp_path / "source", [reviewed()])
    export = tmp_path / "export"
    monkeypatch.setattr("sys.argv", ["export", str(source), "--output", str(export)])
    export_main()
    assert json.loads(capsys.readouterr().out)["tokenizer_ready"] is False
    loaded = load_dataset(source, require_approved=True)
    responses = tmp_path / "responses.jsonl"
    responses.write_text(json.dumps(response_for(loaded)) + "\n")
    config = tmp_path / "run.json"
    config.write_text(run_config().model_dump_json())
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate",
            str(source),
            "--responses",
            str(responses),
            "--run-config",
            str(config),
            "--output",
            str(output),
        ],
    )
    evaluate_main()
    report = json.loads(output.read_text())
    assert report["validated"] == report["total"] == 1
    assert report["dependency_lock_hash"] and report["responses_hash"]
    assert report["run"]["model_id"] == "scripted-test"


def test_sft_jsonl_behavioral_evaluation_and_compare_compatibility(
    tmp_path, monkeypatch
):
    from ai_service.training.compare import compare_reports
    from ai_service.training.evaluation import main as evaluate_main
    from ai_service.training.qwen_data import load_sft_jsonl_file

    sft_dir = tmp_path / "merged_sft"
    sft_dir.mkdir()
    test_rows = [
        {
            "messages": [
                {"role": "system", "content": 'ctx {"saved_build": {"parts": []}}'},
                {
                    "role": "user",
                    "content": "Đổi GPU đi, không lấy MSI, nguồn tối thiểu 650W",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "propose_requirements",
                                "arguments": json.dumps(
                                    {
                                        "items": [
                                            {
                                                "subject": "GPU",
                                                "predicate": "brand",
                                                "operator": "NEQ",
                                                "value": "MSI",
                                                "quote": "không lấy MSI",
                                            },
                                            {
                                                "subject": "PSU",
                                                "predicate": "wattage",
                                                "operator": "GTE",
                                                "value": 650,
                                                "unit": "W",
                                                "quote": "nguồn tối thiểu 650W",
                                            },
                                        ]
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                },
            ],
            "tools": [
                {"type": "function", "function": {"name": "propose_requirements"}},
                {"type": "function", "function": {"name": "search_catalog"}},
            ],
        },
        {
            "messages": [
                {"role": "system", "content": "ctx"},
                {"role": "user", "content": "Xin chào"},
                {"role": "assistant", "content": "Chào bạn!"},
            ],
            "tools": [
                {"type": "function", "function": {"name": "propose_requirements"}},
            ],
        },
    ]
    test_file = sft_dir / "test.jsonl"
    test_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n"
    )
    examples = load_sft_jsonl_file(test_file, split="test")

    # Baseline fails sample 1 (wrong operator EQ instead of NEQ), passes sample 2.
    baseline_preds = [
        {
            "sample_id": examples[0]["sample_id"],
            "request_hash": examples[0]["request_hash"],
            "response": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "p1",
                        "type": "function",
                        "function": {
                            "name": "propose_requirements",
                            "arguments": json.dumps(
                                {
                                    "items": [
                                        {
                                            "subject": "GPU",
                                            "predicate": "brand",
                                            "operator": "EQ",
                                            "value": "MSI",
                                            "quote": "không lấy MSI",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
            },
        },
        {
            "sample_id": examples[1]["sample_id"],
            "request_hash": examples[1]["request_hash"],
            "response": examples[1]["target"],
        },
    ]
    # Adapted model passes both samples (including NEQ + 650W quote_span check).
    adapted_preds = [
        {
            "sample_id": ex["sample_id"],
            "request_hash": ex["request_hash"],
            "response": ex["target"],
        }
        for ex in examples
    ]

    base_run = tmp_path / "base_run.json"
    base_run.write_text(run_config().model_dump_json())
    adapted_run = tmp_path / "adapted_run.json"
    adapted_run.write_text(
        run_config().model_copy(update={"adapter_revision": "lora-v1"}).model_dump_json()
    )
    base_preds_path = tmp_path / "base_preds.jsonl"
    base_preds_path.write_text("\n".join(json.dumps(p) for p in baseline_preds) + "\n")
    adapted_preds_path = tmp_path / "adapted_preds.jsonl"
    adapted_preds_path.write_text(
        "\n".join(json.dumps(p) for p in adapted_preds) + "\n"
    )
    base_out = tmp_path / "base_report.json"
    adapted_out = tmp_path / "adapted_report.json"

    for preds_path, cfg_path, out_path in (
        (base_preds_path, base_run, base_out),
        (adapted_preds_path, adapted_run, adapted_out),
    ):
        monkeypatch.setattr(
            "sys.argv",
            [
                "evaluate",
                str(sft_dir),
                "--split",
                "test",
                "--responses",
                str(preds_path),
                "--run-config",
                str(cfg_path),
                "--output",
                str(out_path),
            ],
        )
        evaluate_main()

    before = json.loads(base_out.read_text())
    after = json.loads(adapted_out.read_text())
    assert before["validated"] == 1 and before["propose_keys_matched"] == 0
    assert before["cases"][0]["error"] == "PROPOSE_KEYS_MISMATCH"
    assert after["validated"] == 2 and after["propose_keys_matched"] == 1
    assert after["saved_build_validated"] == 1 and after["saved_build_total"] == 1

    diff = compare_reports(before, after)
    assert diff["validated_delta"] == 1
