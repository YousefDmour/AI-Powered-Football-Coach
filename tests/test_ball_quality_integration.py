from types import SimpleNamespace
from vision import track_ball
import numpy as np


class Tensor:
    def __init__(self,values):self.values=values
    def cpu(self):return self
    def tolist(self):return self.values


def test_detector_guard_is_applied_to_mapped_source_boxes_and_keeps_top_edge(monkeypatch):
    monkeypatch.setattr(track_ball,'valid_ball',lambda image,box:True)
    boxes=SimpleNamespace(xyxy=Tensor([[1900,670,1920,690],[100,0,110,10]]),conf=Tensor([.9,.9]))
    detector=SimpleNamespace(predict=lambda *args,**kwargs:[SimpleNamespace(boxes=boxes)])
    image=np.zeros((1080,1920,3),dtype=np.uint8)
    assert len(track_ball.detect(detector,image))==2
    result=track_ball.detect(detector,image,edge_guard=True)
    assert [r['bbox'] for r in result]==[[100,0,110,10]]
