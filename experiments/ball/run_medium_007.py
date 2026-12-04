"""Train a larger detector on the existing training split only."""
from experiments.ball import run_ball_pilot as p
out=p.WORK/'pilot_007_medium'; out.mkdir(exist_ok=True)
data=p.WORK/'pilot_006_reviewed/development/data.yaml'
p.choose_device()
model=p.YOLO(str(p.ROOT/'models/yolov8m.pt'))
model.train(data=str(data),epochs=25,imgsz=960,batch=4,device=0,workers=0,amp=True,patience=8,plots=False,seed=42,optimizer='AdamW',lr0=.001,mosaic=.3,close_mosaic=5,scale=.3,project=str(out),name='training',verbose=False)
checkpoint=out/'training/weights/best.pt'
p.write_json(out/'trained_checkpoint.json',dict(checkpoint='training/weights/best.pt',sha256=p.digest(checkpoint),data_yaml_sha256=p.digest(data),limits='Same existing training/validation split; evaluation footage excluded.'))
