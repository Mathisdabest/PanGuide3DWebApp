import importlib
import runpy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import runtime


@pytest.fixture
def unloaded(monkeypatch):
    monkeypatch.setattr(runtime, 'MODEL', None)
    monkeypatch.setattr(runtime, 'MODEL_LOAD_FAILED', False)
    monkeypatch.setattr(runtime, 'ZERO_GPU', False)
    monkeypatch.setattr(runtime, 'DEVICE', 'cpu')
    monkeypatch.delenv('PANGUIDE_MODEL_REPO', raising=False)
    monkeypatch.delenv('SPACES_ZERO_GPU', raising=False)


def test_local_import_does_not_load_weights(monkeypatch, unloaded):
    model_module = importlib.import_module('panguide3d.model')
    def unexpected_load(*args):
        pytest.fail('Local module import must not load weights')
    monkeypatch.setattr(model_module, 'load_model', unexpected_load)
    monkeypatch.setenv('PANGUIDE_WEIGHTS', '/missing/research-checkpoint.pt')
    loaded = runpy.run_path(str(Path(runtime.__file__)))
    assert loaded['MODEL'] is None
    assert loaded['MODEL_LOAD_FAILED'] is False


def test_model_is_loaded_once_across_threads(monkeypatch, unloaded):
    model = object()
    calls = []
    def load(*args):
        calls.append(args)
        return model, 'cpu'
    monkeypatch.setattr(runtime, 'load_model', load)
    with ThreadPoolExecutor(max_workers=4) as pool:
        models = list(pool.map(lambda _: runtime.get_model(), range(8)))
    assert all(value is model for value in models)
    assert len(calls) == 1


def test_failed_local_setup_can_be_retried(monkeypatch, unloaded):
    model = object()
    calls = []
    def load(*args):
        calls.append(args)
        if len(calls) == 1:
            raise FileNotFoundError('private/path')
        return model, 'cpu'
    monkeypatch.setattr(runtime, 'load_model', load)
    with pytest.raises(runtime.ModelUnavailableError) as failure:
        runtime.get_model()
    assert 'private/path' not in str(failure.value)
    assert runtime.MODEL is None
    assert runtime.get_model() is model
    assert runtime.MODEL_LOAD_FAILED is False


def test_zerogpu_startup_failure_keeps_demo_importable(monkeypatch, unloaded):
    model_module = importlib.import_module('panguide3d.model')
    calls = []
    def fail(*args):
        calls.append(args)
        raise FileNotFoundError('missing checkpoint')
    monkeypatch.setattr(model_module, 'load_model', fail)
    monkeypatch.setenv('SPACES_ZERO_GPU', 'true')
    loaded = runpy.run_path(str(Path(runtime.__file__)))
    assert len(calls) == 1
    assert loaded['MODEL'] is None and loaded['MODEL_LOAD_FAILED'] is True
    with pytest.raises(loaded['ModelUnavailableError'], match='startup failed'):
        loaded['get_model']()
    assert len(calls) == 1


def test_infer_initializes_before_prediction(monkeypatch, unloaded):
    model, volume, prediction = object(), object(), object()
    monkeypatch.setattr(runtime, 'load_model', lambda *args: (model, 'cpu'))
    def predict(loaded_model, loaded_volume, device):
        assert loaded_model is model and loaded_volume is volume
        assert device == 'cpu'
        return prediction
    monkeypatch.setattr(runtime, 'predict', predict)
    result, elapsed, peak = runtime.infer(volume)
    assert result is prediction and elapsed >= 0 and peak is None


def test_remote_weights_require_a_pinned_revision(monkeypatch, unloaded):
    import huggingface_hub
    monkeypatch.setenv('PANGUIDE_MODEL_REPO', 'example/model')
    monkeypatch.delenv('PANGUIDE_MODEL_REVISION', raising=False)
    def unexpected_download(*args, **kwargs):
        pytest.fail('An unpinned download must not be attempted')
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', unexpected_download)
    with pytest.raises(runtime.ModelUnavailableError):
        runtime.get_model()
