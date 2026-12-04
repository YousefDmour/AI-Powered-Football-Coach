from pathlib import Path
from experiments.ball import run_ball_pilot as pilot
p=Path('outputs/ball_training/run_resolution_fallback.py')
text=p.read_text().split('results={')[0]
exec(compile(text,str(p),'exec'))
model=pilot.YOLO('models/external/pulse/ball.pt')
print('external classes',model.names,flush=True)
if model.names.get(0) not in ('ball','sports ball','Ball'):raise ValueError(model.names)
results={'SNMOT-123_corrected':compare(soccernet(),False),'local_development':compare(local_frames(),True)}
pilot.write_json(work/'recovery_007/pulse.json',dict(scores=results,model_sha256=pilot.digest(Path('models/external/pulse/ball.pt')),source='https://huggingface.co/AurevinP/PULSE_AI_Models',limits='External training data unknown; evaluation overlap cannot be excluded.'))
