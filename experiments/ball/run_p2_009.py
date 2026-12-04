"""Test a stride-4 small-object detection head on the existing reviewed split."""
from . import run_ball_pilot as p
from ultralytics import settings
p.choose_device()
settings.update({'weights_dir':str(p.ROOT/'models')})
out=p.WORK/'pilot_009_p2';out.mkdir(exist_ok=True)
model=p.YOLO('yolov8n-p2.yaml').load(str(p.WORK/'pilot_003_hard_negatives/training/weights/best.pt'))
model.train(data=str(p.WORK/'pilot_006_reviewed/development/data.yaml'),epochs=20,imgsz=960,batch=2,device=0,workers=0,amp=True,patience=7,plots=False,seed=42,optimizer='AdamW',lr0=.0005,warmup_epochs=1,mosaic=0,close_mosaic=0,scale=.2,project=str(out),name='training',verbose=False)
w=out/'training/weights/best.pt';p.write_json(out/'trained_checkpoint.json',dict(checkpoint='training/weights/best.pt',sha256=p.digest(w),architecture='yolov8n-p2',training_images=490,validation_images=71,limits='Only existing training split; no evaluation footage used.'))
