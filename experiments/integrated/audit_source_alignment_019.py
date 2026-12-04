"""Diagnostic provider GT/image index audit; CPU pixels, no ball models or edits."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import configparser
import csv
import math
from pathlib import Path

import cv2
import numpy as np

from experiments.integrated.evaluate_context_019 import ROOT, digest, read_json, write_new


def load_source(sequence):
    root = ROOT/f'outputs/vision/provider_validation_{sequence}'
    manifest = read_json(root/'manifest.json')
    info = configparser.ConfigParser(interpolation=None)
    info.read(root/'gameinfo.ini', encoding='utf-8-sig')
    ball_ids = {int(k.removeprefix('trackletid_')) for k, v in info['Sequence'].items()
        if k.startswith('trackletid_') and v.split(';')[0].strip().lower() == 'ball'}
    rows = list(csv.reader((root/'provider_gt.txt').read_text(encoding='utf-8-sig').splitlines()))
    boxes = {}
    for row in rows:
        if int(row[1]) in ball_ids:
            x, y, w, h = map(float, row[2:6])
            if w > 0 and h > 0:
                boxes.setdefault(int(row[0]), []).append([x, y, x+w, y+h])
    assert digest(root/'source.mp4') == manifest['source_sha256']
    assert digest(root/'gameinfo.ini') == manifest['gameinfo_sha256']
    assert digest(root/'provider_gt.txt') == manifest['provider_gt_sha256']
    for n, row in enumerate(manifest['frames'], 1):
        assert row['provider_frame'] == n and row['source_frame'] == n-1
        assert int(Path(row['image']).stem) == n
        assert digest(root/row['image']) == row['sha256']
        expected = boxes.get(n, [])
        assert (row['bbox'] == expected[0] and row['visibility'] == 'visible') if len(expected) == 1 else (row['bbox'] is None and row['visibility'] == 'uncertain')
    evidence = dict(sequence=manifest['sequence'], game=manifest['game_id'],
        source_sha256=manifest['source_sha256'], manifest_sha256=digest(root/'manifest.json'),
        provider_gt_sha256=manifest['provider_gt_sha256'], gameinfo_sha256=manifest['gameinfo_sha256'],
        minimum_gt_frame=min(int(r[0]) for r in rows), minimum_ball_gt_frame=min(boxes), maximum_ball_gt_frame=max(boxes),
        ball_track_ids=sorted(ball_ids), downloaded_frames=len(manifest['frames']),
        image_manifest_gt_mapping='JPEGbasename=providerGTframe=source_frame+1',
        every_manifest_box_matches_original_provider_gt=True, every_source_jpeg_hash_verified=True)
    return root, manifest, evidence


def point(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


def pixel_measure(image, bbox):
    x, y, X, Y = bbox
    height, width = image.shape[:2]
    crop = image[max(0, math.floor(y)):min(height, math.ceil(Y)), max(0, math.floor(x)):min(width, math.ceil(X))]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white_fraction = float(np.mean((hsv[:, :, 1] <= 100) & (hsv[:, :, 2] >= 155)))
    cx, cy = point(bbox)
    left, top = max(0, int(cx)-40), max(0, int(cy)-40)
    patch = image[top:min(height, int(cy)+41), left:min(width, int(cx)+41)]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] <= 100) & (hsv[:, :, 2] >= 155)).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    components = []
    for idx in range(1, count):
        xx, yy, ww, hh, area = stats[idx]
        if 2 <= area <= max(100, 2*(X-x)*(Y-y)) and .3 <= ww/hh <= 3.:
            center = [float(centers[idx, 0]+left), float(centers[idx, 1]+top)]
            distance = math.dist(center, (cx, cy))
            if distance <= 40:
                components.append(dict(center=center, error_pixels=distance, area=int(area), bbox=[int(xx+left), int(yy+top), int(xx+ww+left), int(yy+hh+top)]))
    nearest = min(components, key=lambda row: row['error_pixels']) if components else None
    return dict(white_fraction_inside_fixed_gt_box=white_fraction, nearest_white_component=nearest)


def pixel_audit(root, manifest):
    rows = manifest['frames']
    by_number = {row['provider_frame']: row for row in rows}
    @lru_cache(maxsize=7)
    def image(number):
        pixels = cv2.imread(str(root/by_number[number]['image']))
        if pixels is None:
            raise ValueError('Cannot decode verified JPEG')
        return pixels
    records = []
    for row in rows:
        number = row['provider_frame']
        if row['bbox'] is None or not all(number+offset in by_number for offset in range(-2, 3)):
            continue
        previous = by_number[number-1]['bbox']
        motion = math.dist(point(row['bbox']), point(previous)) if previous else None
        measures = {str(offset): pixel_measure(image(number+offset), row['bbox']) for offset in range(-2, 3)}
        records.append(dict(provider_frame=number, source_frame=number-1, bbox=row['bbox'],
            previous_gt_center_step_pixels=motion, measurements=measures))
    summaries = {}
    for threshold in (0, 3, 8, 15):
        selected = [r for r in records if r['previous_gt_center_step_pixels'] is not None and threshold <= r['previous_gt_center_step_pixels'] < 150]
        fractions, errors = {}, {}
        for offset in range(-2, 3):
            values = [r['measurements'][str(offset)] for r in selected]
            ff = [v['white_fraction_inside_fixed_gt_box'] for v in values]
            ee = [v['nearest_white_component']['error_pixels'] if v['nearest_white_component'] else 40. for v in values]
            fractions[str(offset)] = dict(mean=float(np.mean(ff)) if ff else None, median=float(np.median(ff)) if ff else None)
            errors[str(offset)] = dict(mean=float(np.mean(ee)) if ee else None, median=float(np.median(ee)) if ee else None)
        fraction_wins, error_wins = Counter(), Counter()
        for record in selected:
            ff = sorted([(r['white_fraction_inside_fixed_gt_box'], int(k)) for k, r in record['measurements'].items()], reverse=True)
            ee = sorted([(r['nearest_white_component']['error_pixels'] if r['nearest_white_component'] else 40., int(k)) for k, r in record['measurements'].items()])
            if ff[0][0]-ff[1][0] >= .03:
                fraction_wins[str(ff[0][1])] += 1
            if ee[1][0]-ee[0][0] >= 1.:
                error_wins[str(ee[0][1])] += 1
        summaries[str(threshold)] = dict(previous_gt_step_at_least_pixels=threshold, frames=len(selected),
            fixed_gt_box_white_fraction_by_image_offset=fractions,
            nearest_white_component_error_by_image_offset=errors,
            unique_white_fraction_offset_winners_margin_at_least_03=dict(fraction_wins),
            unique_component_distance_offset_winners_margin_at_least_1px=dict(error_wins))
    image.cache_clear()
    return dict(records=records, motion_strata=summaries,
        pixel_proxy_limits='White components are image heuristics, not ball identity. Hands, shirts and field markings can contaminate them. Offset=+1 means use nextJPEG at the SAME providerGTbox. These diagnostics cannot justify automatic GT shifts or relabeling.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    report = dict(schema='dense_source_alignment_diagnostic019', script_sha256=digest(__file__), cases={},
        no_model_inference=True, labels_or_existing_results_changed=False,
        exposure='191/192 pixel diagnostics only;196 hashes/index only, no new visual or pixel-location inspection.')
    for sequence in (191, 192, 196):
        root, manifest, evidence = load_source(sequence)
        if sequence != 196:
            evidence['pixel_audit'] = pixel_audit(root, manifest)
        else:
            evidence['pixel_audit'] = None
        report['cases'][str(sequence)] = evidence
        print(sequence, 'index/hash verified', evidence.get('pixel_audit', {}).get('motion_strata', {}).get('8') if evidence['pixel_audit'] else 'no196pixelinspection', flush=True)
    write_new(args.output, report)


if __name__ == '__main__':
    main()
