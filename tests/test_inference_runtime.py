from types import SimpleNamespace

from vision.inference_runtime import inference_device


def test_predictor_device_takes_precedence_over_source_storage():
    detector = SimpleNamespace(device='cpu', predictor=SimpleNamespace(device='cuda:0', model=SimpleNamespace(device='cuda:1')))
    assert inference_device(detector) == 'cuda:0'


def test_backend_device_is_used_when_predictor_has_no_device():
    detector = SimpleNamespace(device='cpu', predictor=SimpleNamespace(model=SimpleNamespace(device='cuda:1')))
    assert inference_device(detector) == 'cuda:1'


def test_uninitialized_predictor_does_not_claim_source_model_device():
    assert inference_device(SimpleNamespace(device='cpu')) == 'unreported'
    assert inference_device(SimpleNamespace(device='cuda:0', predictor=None)) == 'unreported'
