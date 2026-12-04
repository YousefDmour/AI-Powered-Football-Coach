from experiments.ball import run_ball_pilot as p
out=p.WORK/'pilot_007_medium';model=p.YOLO(str(out/'training/weights/last.pt'))
model.train(resume=True)
w=out/'training/weights/best.pt';p.write_json(out/'trained_checkpoint.json',dict(checkpoint='training/weights/best.pt',sha256=p.digest(w),limits='Existing 490-image training split; validation-selected checkpoint.'))
