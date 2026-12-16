import importlib
import sys

import pytest

from unipkainfer.pka_predictor.api import (
    PredictionConfig,
    _run_inference,
)


def test_vendored_runtime_uses_only_package_qualified_names():
    pytest.importorskip("lmdb")
    modules_before = set(sys.modules)

    runtime = importlib.import_module("unipkainfer.unicoreinfer")
    unimol = importlib.import_module("unipkainfer.unimol")

    modules_added = set(sys.modules) - modules_before
    assert runtime.__name__ == "unipkainfer.unicoreinfer"
    assert unimol.__name__ == "unipkainfer.unimol"
    assert "unicoreinfer" not in modules_added
    assert "unimol" not in modules_added


def test_legacy_predictor_calls_vendored_inference_directly(monkeypatch, tmp_path):
    infer = pytest.importorskip("unipkainfer.unimol.infer")
    model_dir = tmp_path / "models"
    checkpoint = model_dir / "fold_2" / "checkpoint_best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    captured = {}

    def mock_run_inference(input_args):
        captured["input_args"] = input_args

    monkeypatch.setattr(infer, "run_inference", mock_run_inference)
    monkeypatch.setattr(
        "unipkainfer.pka_predictor.api.torch.cuda.is_available",
        lambda: False,
    )
    monkeypatch.setattr(
        "unipkainfer.pka_predictor.api.ensure_checkpoint",
        lambda configured_model_dir, fold: checkpoint,
    )

    _run_inference(
        tmp_path / "processed",
        tmp_path / "results",
        "example",
        PredictionConfig(model_dir=model_dir, verbose=False),
    )

    input_args = captured["input_args"]
    assert input_args[0] == str(tmp_path / "processed")
    assert str(tmp_path / "results" / "fold_2") in input_args
    assert "--cpu" in input_args
    assert "--user-dir" not in input_args
