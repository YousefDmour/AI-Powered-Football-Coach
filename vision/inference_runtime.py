"""Observe the predictor backend, not an unfused source-model storage copy."""
def inference_device(detector):
    predictor=getattr(detector,'predictor',None)
    device=getattr(predictor,'device',None)
    if device is None:device=getattr(getattr(predictor,'model',None),'device',None)
    return str(device) if device is not None else 'unreported'
