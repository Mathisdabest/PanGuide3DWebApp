"""Load weights on demand locally and at startup for ZeroGPU compatibility."""
import os, time, threading
import spaces  # must precede CUDA initialization on ZeroGPU
import torch
from panguide3d.model import load_model
from panguide3d.predict import predict

DEVICE = os.environ.get('PANGUIDE_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
ZERO_GPU = os.environ.get('SPACES_ZERO_GPU', '').strip().lower() in ('1', 't', 'true')
MODEL = None
MODEL_LOCK = threading.Lock()
MODEL_LOAD_FAILED = False
if DEVICE == 'cpu': torch.set_num_threads(min(4, os.cpu_count() or 1))


class ModelUnavailableError(RuntimeError):
    """Live inference could not initialize its verified model."""


def get_model():
    global MODEL, DEVICE, MODEL_LOAD_FAILED
    with MODEL_LOCK:
        if MODEL is not None:
            return MODEL
        # ZeroGPU CUDA placement must happen during module initialization.
        if ZERO_GPU and MODEL_LOAD_FAILED:
            raise ModelUnavailableError('Model startup failed; check the checkpoint and restart the app.')
        try:
            weights = os.environ.get('PANGUIDE_WEIGHTS')
            if os.environ.get('PANGUIDE_MODEL_REPO'):
                from huggingface_hub import hf_hub_download
                revision = os.environ.get('PANGUIDE_MODEL_REVISION')
                if not revision:
                    raise ValueError('A pinned PANGUIDE_MODEL_REVISION is required')
                weights = hf_hub_download(os.environ['PANGUIDE_MODEL_REPO'], 'panguide3d.pt',
                                         revision=revision, token=os.environ.get('HF_TOKEN'))
            model, device = load_model(weights, DEVICE)
        except Exception:
            MODEL_LOAD_FAILED = True
            raise ModelUnavailableError('The verified checkpoint could not be loaded. Check the model path and device settings.') from None
        MODEL, DEVICE = model, device
        MODEL_LOAD_FAILED = False
        return MODEL


if ZERO_GPU:
    try:
        get_model()
    except ModelUnavailableError:
        pass  # Cached results and CT preview remain available.


@spaces.GPU(duration=60)
def _infer_on_device(volume):
    start = time.perf_counter()
    if DEVICE == 'cuda': torch.cuda.reset_peak_memory_stats()
    prediction = predict(MODEL, volume, device=DEVICE)
    if DEVICE == 'mps': torch.mps.synchronize()
    elapsed = round(time.perf_counter()-start,3)
    peak = torch.cuda.max_memory_allocated() if DEVICE == 'cuda' else None
    return prediction, elapsed, peak


def infer(volume):
    get_model()
    return _infer_on_device(volume)
