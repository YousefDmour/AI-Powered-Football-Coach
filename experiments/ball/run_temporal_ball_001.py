"""Controlled single-frame versus causal three-frame ball heatmap pilot."""
import argparse
from collections import deque
import math
import time

from . import run_airborne_005 as airborne
from . import prepare_temporal_ball_001 as source
from .run_grass_filter_001 import load_data
from vision.ball_tracking import BallTrack

bench, pilot = airborne.bench, airborne.pilot
torch, cv2, np = bench.torch, bench.cv2, bench.np
nn = torch.nn
ROOT = source.ROOT
WIDTH, HEIGHT = 640, 360
PATCH_W, PATCH_H = 160, 128
EPOCHS, SEED = 16, 42
THRESHOLDS = (.06,.10,.20,.30,.40,.50,.60,.70,.80,.90)


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels,out_channels,3,stride,padding=1,bias=False),
                         nn.BatchNorm2d(out_channels),nn.ReLU())


class Heatmap(nn.Module):
    def __init__(self):
        super().__init__()
        self.high = nn.Sequential(conv(3,12,2),conv(12,12))
        self.middle = nn.Sequential(conv(12,20,2),conv(20,20))
        self.low = nn.Sequential(conv(20,28,2),conv(28,28))
        self.merge_mid = conv(48,20)
        self.merge_high = conv(32,16)
        self.output = nn.Conv2d(16,1,1)
        nn.init.constant_(self.output.bias,-4.6)

    def forward(self, images):
        fine = self.high(images)
        middle = self.middle(fine)
        coarse = self.low(middle)
        up = nn.functional.interpolate
        fused = self.merge_mid(torch.cat((middle,up(coarse,size=middle.shape[-2:],mode="nearest")),1))
        return self.output(self.merge_high(torch.cat((fine,up(fused,size=fine.shape[-2:],mode="nearest")),1)))[:,0]


def read_frame(root, frame, width, height):
    path = root / frame["image"]
    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != (height, width):
        raise ValueError(f"Invalid source frame: {path}")
    return image


def grayscale(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def target_point(frame):
    if frame["bbox"] is None:
        return None
    x,y = bench.pilot.center(frame["bbox"])
    return x*WIDTH/frame["width"],y*HEIGHT/frame["height"]


def load_training(test_hashes, root=ROOT/"data", manifest_name="manifest.json"):
    manifest = pilot.read_json(root/manifest_name)
    splits = {"train":[],"val":[]}
    games = {key:set() for key in splits}
    for clip in manifest["clips"]:
        split = clip["split"]
        games[split].add(clip["game"])
        frames = clip["frames"]
        numbers = [r["source_frame"] for r in frames]
        if numbers != list(range(numbers[0],numbers[0]+len(numbers))):
            raise ValueError("Training window has a frame gap")
        images, points = [],[]
        for frame in frames:
            digest = pilot.digest(root/frame["image"])
            if digest != frame["sha256"] or digest in test_hashes:
                raise ValueError("Training image changed or overlaps evaluation")
            images.append(grayscale(read_frame(root, frame, frame["width"], frame["height"])))
            points.append(target_point(frame))
        for i in range(2,len(frames)):
            if points[i] is not None or (split == "train" and frames[i].get("visibility") == "not_visible"):
                splits[split].append((tuple(images[i-2:i+1]),tuple(points[i-2:i+1])))
    if games["train"] & games["val"]:
        raise ValueError("Training and validation matches overlap")
    return splits


class Patches(torch.utils.data.Dataset):
    def __init__(self, records):
        self.records = records
        self.rng = np.random.default_rng(SEED)

    def __len__(self):
        return 2*len(self.records)

    def __getitem__(self, index):
        images, points = self.records[index//2]
        if points[-1] is None:
            left = int(self.rng.integers(0,WIDTH-PATCH_W+1))
            top = int(self.rng.integers(0,HEIGHT-PATCH_H+1))
            target = None
        else:
            x,y = points[-1]
            # Random position within the crop avoids training the center as a prior.
            left = int(np.clip(x-self.rng.integers(22,PATCH_W-22),0,WIDTH-PATCH_W))
            top = int(np.clip(y-self.rng.integers(18,PATCH_H-18),0,HEIGHT-PATCH_H))
            target = (x-left,y-top)
        if index % 2 and all(point is not None for point in points):
            # A negative crop comes from a labeled sequence and excludes the ball
            # plus margin in each of the three input frames.
            for _ in range(30):
                lx = int(self.rng.integers(0,WIDTH-PATCH_W+1))
                ty = int(self.rng.integers(0,HEIGHT-PATCH_H+1))
                if all(not (lx-10 <= px <= lx+PATCH_W+10 and ty-10 <= py <= ty+PATCH_H+10)
                       for px,py in points):
                    left,top,target = lx,ty,None
                    break
        patch = np.stack([image[top:top+PATCH_H,left:left+PATCH_W] for image in images])
        if self.rng.random() < .5:
            patch = patch[:,:,::-1]
            if target is not None:
                target = (PATCH_W-1-target[0],target[1])
        jitter = self.rng.uniform(.80,1.2)
        patch = (patch.astype(np.float32)*jitter+self.rng.uniform(-13,13)).clip(0,255).astype(np.uint8)
        if target is None:
            coordinates = (-100,-100)
        else:
            coordinates = (min(PATCH_W//2-1,max(0,round(target[0]/2))),
                           min(PATCH_H//2-1,max(0,round(target[1]/2))))
        return patch,np.array(coordinates,dtype=np.int64)


def network_input(images, mode):
    tensor = images.cuda().float().div_(255)
    return tensor if mode==3 else tensor[:,2:3].expand(-1,3,-1,-1)


def focal_loss(logits, coordinates):
    y,x = torch.meshgrid(torch.arange(logits.shape[1],device="cuda"),
                         torch.arange(logits.shape[2],device="cuda"),indexing="ij")
    distance = (x-coordinates[:,0,None,None]).square()+(y-coordinates[:,1,None,None]).square()
    gaussian = torch.exp(-distance/2)
    mask = distance==0
    prob = logits.sigmoid()
    positive = nn.functional.softplus(-logits)*(1-prob).square()*mask
    negative = nn.functional.softplus(logits)*prob.square()*(1-gaussian).pow(4)*(~mask)
    return (positive+negative).sum()/mask.sum().clamp_min(1)


def train(records, mode):
    torch.manual_seed(SEED)
    model = Heatmap().cuda()
    data = torch.utils.data.DataLoader(Patches(records),batch_size=24,shuffle=True,
                                      generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    for epoch in range(EPOCHS):
        total = 0.
        for patches,coordinates in data:
            loss = focal_loss(model(network_input(patches,mode)),coordinates.cuda())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        if epoch==0 or (epoch+1)%4==0:
            print(f"{mode} frame(s), epoch {epoch+1}/{EPOCHS}: {total/len(data):.4f}",flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model, sequences, mode):
    pixels = network_input(torch.from_numpy(np.asarray(sequences)),mode)
    scores = model(pixels).sigmoid().flatten(1)
    confidence,index = scores.max(1)
    return [(2*(i%(WIDTH//2)),2*(i//(WIDTH//2)),score)
            for i,score in zip(index.cpu().tolist(),confidence.cpu().tolist())]


def validation_threshold(model, records, mode):
    detections=[]
    for start in range(0,len(records),16):
        batch=records[start:start+16]
        predictions=predict(model,[images for images,_ in batch],mode)
        for (_,points),(x,y,score) in zip(batch,predictions,strict=True):
            error=math.dist(points[-1],(x,y))
            detections.append((score,error<=20*WIDTH/1920))
    results={}
    for threshold in THRESHOLDS:
        shown=sum(score>=threshold for score,_ in detections)
        correct=sum(score>=threshold and good for score,good in detections)
        results[threshold]={"visible":len(detections),"shown":shown,"correct":correct,
                            "f1":2*correct/(len(detections)+shown)}
    threshold=max(THRESHOLDS,key=lambda value:(results[value]["f1"],value))
    return threshold,results


def score_clip(model, mode, threshold, root, clip):
    tracker=BallTrack()
    history=deque(maxlen=3)
    prior_hist=None
    rows=[]
    width, height = clip["width"], clip["height"]
    first = grayscale(read_frame(root, clip["frames"][0], width, height))
    for _ in range(5):
        predict(model,[[first]*3],mode)
    for frame in clip["frames"]:
        image = read_frame(root, frame, width, height)
        gray = grayscale(image)
        thumb = cv2.cvtColor(cv2.resize(image, (160, 90)), cv2.COLOR_BGR2HSV)
        hist=cv2.calcHist([thumb],[0,1],None,[24,16],[0,180,0,256])
        cv2.normalize(hist,hist)
        if prior_hist is not None and cv2.compareHist(prior_hist,hist,cv2.HISTCMP_BHATTACHARYYA)>.65:
            tracker.reset()
            history.clear()
        prior_hist=hist
        history.append(gray)
        stack=[history[0]]*(3-len(history))+list(history)
        start=time.perf_counter()
        (x,y,confidence),=predict(model,[stack],mode)
        px,py=x*width/WIDTH,y*height/HEIGHT
        detection=(px,py) if confidence>=threshold else None
        candidates=([{"bbox":[px-4,py-4,px+4,py+4],"confidence":confidence}] if detection else [])
        obs=tracker.update(frame["source_frame"],candidates,global_search=True)
        elapsed=(time.perf_counter()-start)*1000
        point=(obs["x"],obs["y"]) if obs["state"]=="observed" else None
        truth=bench.ground_truth(frame)
        rows.append({"source_frame":frame["source_frame"],"visibility":frame["visibility"],
                     "raw":detection,"track":point,
                     "raw_error":math.dist(detection,truth) if detection and truth else None,
                     "track_error":math.dist(point,truth) if point and truth else None,
                     "module_ms":elapsed})
    return rows


def totals(rows):
    visible=[r for r in rows if r["visibility"]=="visible"]
    absent=[r for r in rows if r["visibility"]=="not_visible"]
    def correct(r,key):
        return r[key] is not None and r[key]<=20
    return {"visible":len(visible),"raw_correct":sum(correct(r,"raw_error") for r in visible),
            "track_correct":sum(correct(r,"track_error") for r in visible),
            "track_wrong":sum(r["track"] is not None and not correct(r,"track_error") for r in visible),
            "absent":len(absent),"raw_false":sum(r["raw"] is not None for r in absent),
            "track_false":sum(r["track"] is not None for r in absent)}


def run():
    pilot.choose_device()
    cv2.setNumThreads(1)
    evaluation=airborne.frozen_sources()
    reviewed_root=airborne.prior.RUN/"holdout_input"
    reviewed,=load_data(reviewed_root)["clips"]
    reviewed_spec={"group":"reviewed_match","frames":[frame["source_frame"] for frame in reviewed["frames"]]}
    evaluation.append((reviewed_root,reviewed_spec,reviewed))
    hashes={frame["sha256"] for _,_,clip in evaluation for frame in clip["frames"]}
    records=load_training(hashes)
    output=ROOT/"comparison"
    output.mkdir(exist_ok=True)
    print("Samples:",{split:len(items) for split,items in records.items()},flush=True)
    report={"protocol":{"training_manifest_sha256":pilot.digest(ROOT/"data/manifest.json"),
                        "airborne_selection_sha256":pilot.digest(airborne.airborne.SELECTION),
                        "epochs":EPOCHS,"input_size":[WIDTH,HEIGHT],"center_tolerance_px":20,
                        "timing_scope":"GPU heatmap, transfer and ball tracker. Excludes decoding, resizing and player inference."},
            "models":{}}
    for mode in (1,3):
        model=train(records["train"],mode)
        torch.save(model.state_dict(),output/f"{mode}_frames.pt")
        threshold,validation=validation_threshold(model,records["val"],mode)
        print(f"{mode} frame(s) threshold {threshold}: {validation[threshold]}",flush=True)
        groups={"aerial_positive":[],"absence_control":[],"reviewed_match":[]}
        clips={}
        for root,spec,clip in evaluation:
            rows=score_clip(model,mode,threshold,root,clip)
            chosen=set(spec["frames"])
            groups[spec["group"]].extend(row for row in rows if row["source_frame"] in chosen)
            clips[clip["sequence"]]=rows
        stats={group:totals(rows) for group,rows in groups.items()}
        p95=round(float(np.percentile([row["module_ms"] for rows in clips.values() for row in rows],95)),2)
        report["models"][str(mode)]={"threshold":threshold,"validation":validation,"scores":stats,
                                     "p95_module_ms":p95,"clips":clips}
        pilot.write_json(output/"report.json",report)
        print(mode,stats,"module p95 ms",p95,flush=True)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
