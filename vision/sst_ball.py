"""Inference adapter for the public SoccerNet SST Faster R-CNN checkpoint.

Upstream: https://github.com/rvandeghen/SST (BSD-3-Clause).
The checkpoint may overlap evaluation games; report local evaluations as development.
"""
from argparse import Namespace
from types import SimpleNamespace


class SSTBallDetector:
    names = {1: 'ball', 2: 'player', 3: 'goalkeeper', 4: 'referee', 5: 'side referee', 6: 'staff'}

    def __init__(self, checkpoint, device=None):
        import torch
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        from torchvision.models.detection.anchor_utils import AnchorGenerator
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        # Allow only the known upstream anchor container and argument namespace;
        # do not disable PyTorch's restricted checkpoint loader.
        with torch.serialization.safe_globals([
                (AnchorGenerator, 'models.anchor_utils.AnchorGenerator'), Namespace]):
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model = fasterrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=7,
            rpn_anchor_generator=saved['anchor_generator'])
        self.model.load_state_dict(saved['model'], strict=True)
        self.model.to(self.device).eval()

    def predict(self, image, classes=None, conf=.05, imgsz=1920, verbose=False):
        import cv2
        torch = self.torch
        height, width = image.shape[:2]
        self.model.transform.min_size = (round(imgsz * min(height, width) / max(height, width)),)
        self.model.transform.max_size = imgsz
        tensor = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        tensor = tensor.to(device=self.device, dtype=torch.float32) / 255
        with torch.inference_mode():
            result = self.model([tensor])[0]
        selected = result['scores'] >= conf
        if classes is not None:
            selected &= torch.isin(result['labels'], torch.tensor(classes, device=self.device))
        boxes = SimpleNamespace(xyxy=result['boxes'][selected], conf=result['scores'][selected])
        return [SimpleNamespace(boxes=boxes)]
