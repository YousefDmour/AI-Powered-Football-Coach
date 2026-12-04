"""Opt-in, causal measured-motion control; production defaults stay unchanged.

V2 is one refinement of the frozen V1 development hypothesis: sparse measured
same-person episodes may survive bounded missing/outside-radius slots, while a
strict-majority camera consensus excludes individually moving witness outliers.
V1 emitted no additions on development because short episodes and an all-witness
camera veto discarded its motion evidence. No parameter search or holdout result
selected this refinement. See TEMPORAL_CONTROL_PROFILE for the frozen limits.

Only a current measured ball/person can receive control. This does not infer
live/dead play, fill missing balls, establish identity, or validate accuracy.
"""
from collections import deque
from copy import deepcopy
from itertools import combinations
import math

from vision.possession import Possession, TEAMS


# Candidate definition written before V2 review scoring or holdout inspection.
TEMPORAL_CONTROL_PROFILE = {
    'schema': 'temporal_visible_control023',
    'version': 'bounded_sparse_camera_consensus_v2',
    'provenance': 'one conceptual V1 refinement after zero development additions; no holdout inspection',
    'v1_module_sha256': '126e4956b02f1edd84097598c3d4d07dd7e1ea5b0ba6d2b47752e818d87ad6e4',
    'baseline_acquisition_radius': .23,
    'motion_observation_radius': .60,
    'motion_acquisition_radius': .50,
    'motion_release_radius': .50,
    'maximum_gap_seconds': .08,
    'history_seconds': .24,
    'minimum_observations': 3,
    'minimum_camera_witnesses': 3,
    'minimum_camera_spread_heights': 1.,
    'maximum_camera_residual_heights': .06,
    'camera_consensus': 'strict majority of all available other same-track witnesses',
    'maximum_relative_step_heights': .16,
    'maximum_relative_path_heights': .30,
    'minimum_corrected_ball_path_heights': .08,
    'minimum_corrected_player_path_heights': .04,
    'minimum_direction_alignment': .50,
    'minimum_ball_player_path_ratio': .40,
    'maximum_ball_player_path_ratio': 2.50,
    'missing_ball_policy': 'never emit; bounded gaps retain earlier measured observations only',
    'cuts_and_vetoes': 'reset motion episode; never bridge a hard veto',
    'stationary_waiting': 'baseline semantic limitation remains; no motion additions',
    'camera_estimate': 'deterministic pair similarity hypotheses, majority inliers, least-squares refit',
}


def _geometry(row):
    try:
        left, top, right, bottom = (float(row[k]) for k in ('x1', 'y1', 'x2', 'y2'))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(map(math.isfinite, (left, top, right, bottom))) or right <= left or bottom <= top:
        return None
    return ((left+right)/2, bottom, bottom-top)


def _assess_radius(ball, players, radius):
    """Expand only the distance guard, keeping every base rival/team/context veto.

    The base class has fixed .23/.35 radii. Its ball and geometry validation is
    reused first; the checks below mirror its guards for farther observations.
    No alternate player is selected when the actual nearest one is vetoed.
    """
    baseline = Possession.assess(ball, players)
    if baseline['reason'] != 'ball_away_from_feet':
        return baseline
    bx, by = float(ball['x']), float(ball['y'])
    ranked = []
    for row in players:
        geometry = _geometry(row)
        if geometry is None:
            continue
        left, right = float(row['x1']), float(row['x2'])
        distance = math.hypot(bx-min(right, max(left, bx)), by-geometry[1])/geometry[2]
        ranked.append((distance, row))
    ranked.sort(key=lambda item: item[0])
    distance, row = ranked[0]  # base validation already established valid people

    def result(reason, candidate=None):
        return dict(candidate=candidate, reason=reason, distance_ratio=distance)

    if distance > radius:
        return result('ball_away_from_feet')
    track, team = row.get('track_id'), row.get('team')
    if any(other.get('team') != team and gap <= distance+.10 for gap, other in ranked[1:]):
        return result('contested')
    if not track or team not in TEAMS:
        return result('player_team_unknown')
    try:
        blue, white = float(row.get('blue') or 0), float(row.get('white') or 0)
    except (TypeError, ValueError):
        blue = white = 0
    if blue >= .12 and white >= .30:
        return result('mixed_shirts')
    if row.get('control_context') == 'contested':
        return result('context_contested')
    raw = row.get('raw_team')
    if raw in TEAMS and raw != team:
        return result('team_conflict')
    return result('candidate', (track, team))


def _fit_similarity(pairs, height):
    n = len(pairs)
    px = sum(p[0] for p, _ in pairs)/n
    py = sum(p[1] for p, _ in pairs)/n
    qx = sum(q[0] for _, q in pairs)/n
    qy = sum(q[1] for _, q in pairs)/n
    spread = sum((p[0]-px)**2+(p[1]-py)**2 for p, _ in pairs)
    if math.sqrt(spread/n)/height < TEMPORAL_CONTROL_PROFILE['minimum_camera_spread_heights']:
        return None
    a = sum((p[0]-px)*(q[0]-qx)+(p[1]-py)*(q[1]-qy) for p, q in pairs)/spread
    b = sum((p[0]-px)*(q[1]-qy)-(p[1]-py)*(q[0]-qx) for p, q in pairs)/spread
    if not .80 <= math.hypot(a, b) <= 1.25:
        return None
    tx, ty = qx-a*px+b*py, qy-b*px-a*py

    def transform(point):
        return a*point[0]-b*point[1]+tx, b*point[0]+a*point[1]+ty

    return transform


def _camera(previous, current, owner, height):
    """Estimate shared motion from a spatially spread strict majority, never owner."""
    pairs = [(point, current['people'][key]) for key, point in previous['people'].items()
             if key != owner and key in current['people']]
    required = max(TEMPORAL_CONTROL_PROFILE['minimum_camera_witnesses'], len(pairs)//2+1)
    if len(pairs) < required:
        return None
    threshold = TEMPORAL_CONTROL_PROFILE['maximum_camera_residual_heights']
    best = None
    # This is a deterministic robust geometric fit, not random sampling or a
    # control-parameter sweep. Every spatially separated witness pair is eligible.
    for subset in (pairs, *combinations(pairs, 2)):
        transform = _fit_similarity(subset, height)
        if transform is None:
            continue
        residuals = [math.dist(transform(p), q[:2])/height for p, q in pairs]
        inliers = [pair for pair, residual in zip(pairs, residuals) if residual <= threshold]
        if len(inliers) < required:
            continue
        score = (-len(inliers), sum(r for r in residuals if r <= threshold))
        if best is None or score < best[0]:
            best = (score, inliers)
    if best is None:
        return None
    transform = _fit_similarity(best[1], height)
    if transform is None:
        return None
    inliers = [pair for pair in pairs if math.dist(transform(pair[0]), pair[1][:2])/height <= threshold]
    if len(inliers) < required:
        return None
    # Recheck actual majority and spatial support after the final inlier refit.
    refined = _fit_similarity(inliers, height)
    if refined is None:
        return None
    final_support = [pair for pair in pairs
                     if math.dist(refined(pair[0]), pair[1][:2])/height <= threshold]
    if len(final_support) < required or _fit_similarity(final_support, height) is None:
        return None
    return refined


class TemporalPossession(Possession):
    """Opt-in temporal profile with the same update and counts contract as Possession."""

    def __init__(self, fps):
        super().__init__(fps)
        self.motion_required = max(self.required, TEMPORAL_CONTROL_PROFILE['minimum_observations'])
        self.maximum_gap_frames = math.floor(TEMPORAL_CONTROL_PROFILE['maximum_gap_seconds']*fps+1e-9)
        self.motion_history = deque(maxlen=max(self.window, self.motion_required))
        self._motion = {'supported': False, 'reason': 'motion_history_short', 'frames': 0}
        self._temporal_owner = None
        self._used_extension = False

    @staticmethod
    def profile():
        return deepcopy(TEMPORAL_CONTROL_PROFILE)

    @staticmethod
    def _observe(ball, players):
        # Inspect vetoes even beyond the observation radius so that a forbidden
        # observation cannot become an innocuous distance gap in motion history.
        assessed = _assess_radius(ball, players, math.inf)
        if assessed['candidate'] is None:
            if assessed['reason'] != 'ball_missing':
                return None
            # The missing ball remains unknown. Keep owner metadata solely so a
            # known shirt/context veto during the gap cannot later be bridged.
            return {'gap': True, 'reason': 'ball_missing',
                    'rows': tuple(row.copy() for row in players)}
        if assessed['distance_ratio'] > TEMPORAL_CONTROL_PROFILE['motion_observation_radius']:
            # The nearest person may be unrelated to the current episode owner.
            # Retain all owner metadata so its known veto cannot hide in this gap.
            return {'gap': True, 'reason': 'ball_away_from_feet',
                    'rows': tuple(row.copy() for row in players)}
        people = {}
        duplicate = set()
        for row in players:
            geometry, track = _geometry(row), row.get('track_id')
            if geometry is None or not track:
                continue
            if track in people:
                duplicate.add(track)
            people[track] = geometry
        for track in duplicate:
            people.pop(track, None)
        key = assessed['candidate']
        if key[0] not in people:
            return None
        return {'key': key, 'ball': (float(ball['x']), float(ball['y'])),
                'foot': people[key[0]], 'people': people,
                'distance_ratio': assessed['distance_ratio']}

    def _motion_evidence(self):
        if self.motion_history[-1] is None or self.motion_history[-1].get('gap'):
            return {'supported': False, 'reason': 'current_motion_measurement_missing', 'frames': 0, 'gaps': 0}
        episode, gaps = [], 0
        for item in reversed(self.motion_history):
            if item is None:
                break
            if item.get('gap'):
                owners = [row for row in item.get('rows', ())
                          if episode and row.get('track_id') == episode[0]['key'][0]]
                # An ambiguous duplicate identity cannot erase a known veto or
                # bridge the episode, matching measured-observation handling.
                if len(owners) > 1:
                    break
                owner = owners[0] if owners else None
                if owner is not None:
                    try:
                        blue, white = float(owner.get('blue') or 0), float(owner.get('white') or 0)
                    except (TypeError, ValueError):
                        blue = white = 0
                    if (owner.get('team') != episode[0]['key'][1]
                            or owner.get('control_context') == 'contested'
                            or (blue >= .12 and white >= .30)
                            or (owner.get('raw_team') in TEAMS
                                and owner.get('raw_team') != owner.get('team'))):
                        break
                gaps += 1
                if gaps > self.maximum_gap_frames:
                    break
                continue
            if episode and item['key'] != episode[0]['key']:
                break
            episode.append(item)
        episode.reverse()
        result = {'supported': False, 'reason': 'motion_history_short', 'frames': len(episode),
                  'gaps': min(gaps, self.maximum_gap_frames)}
        if len(episode) < self.motion_required:
            return result
        ball_path = player_path = relative_path = alignment_numerator = alignment_denominator = 0.
        for previous, current in zip(episode, episode[1:]):
            height = (previous['foot'][2]+current['foot'][2])/2
            camera = _camera(previous, current, current['key'][0], height)
            if camera is None:
                return {**result, 'reason': 'camera_motion_unresolved'}
            prior_ball, prior_foot = camera(previous['ball']), camera(previous['foot'])
            ball_delta = tuple((current['ball'][i]-prior_ball[i])/height for i in range(2))
            foot_delta = tuple((current['foot'][i]-prior_foot[i])/height for i in range(2))
            residual = math.dist(ball_delta, foot_delta)
            if residual > TEMPORAL_CONTROL_PROFILE['maximum_relative_step_heights']:
                return {**result, 'reason': 'ball_player_departure'}
            ball_step, foot_step = math.hypot(*ball_delta), math.hypot(*foot_delta)
            ball_path += ball_step
            player_path += foot_step
            relative_path += residual
            alignment_numerator += sum(x*y for x, y in zip(ball_delta, foot_delta))
            alignment_denominator += ball_step*foot_step
        result.update(ball_path_heights=ball_path, player_path_heights=player_path,
                      relative_path_heights=relative_path)
        if (ball_path < TEMPORAL_CONTROL_PROFILE['minimum_corrected_ball_path_heights']
                or player_path < TEMPORAL_CONTROL_PROFILE['minimum_corrected_player_path_heights']):
            return {**result, 'reason': 'insufficient_independent_motion'}
        if relative_path > TEMPORAL_CONTROL_PROFILE['maximum_relative_path_heights']:
            return {**result, 'reason': 'ball_player_departure'}
        ratio = ball_path/player_path
        alignment = alignment_numerator/alignment_denominator if alignment_denominator else -1.
        if (not TEMPORAL_CONTROL_PROFILE['minimum_ball_player_path_ratio'] <= ratio
                <= TEMPORAL_CONTROL_PROFILE['maximum_ball_player_path_ratio']
                or alignment < TEMPORAL_CONTROL_PROFILE['minimum_direction_alignment']):
            return {**result, 'reason': 'ball_player_motion_inconsistent'}
        return {**result, 'supported': True, 'reason': 'measured_joint_motion',
                'direction_alignment': alignment, 'ball_player_path_ratio': ratio}

    def assess(self, ball, players, retained=None):
        baseline = Possession.assess(ball, players, retained)
        if retained == self._temporal_owner and not self._motion['supported']:
            baseline = Possession.assess(ball, players)
        if baseline['candidate'] or baseline['reason'] != 'ball_away_from_feet' or not self._motion['supported']:
            return baseline
        current = self.motion_history[-1]
        if current is None or current.get('gap'):
            return baseline
        widened = _assess_radius(ball, players, TEMPORAL_CONTROL_PROFILE['motion_acquisition_radius'])
        if widened['candidate'] == current['key']:
            self._used_extension = True
            return widened
        return baseline

    def update(self, ball, players, cut=False):
        players = list(players)
        if cut:
            self.motion_history.clear()
            self._temporal_owner = None
        self.motion_history.append(self._observe(ball, players))
        self._motion = self._motion_evidence()
        self._used_extension = False
        team, _ = super().update(ball, players, cut=cut)
        recovered = False
        current = self.motion_history[-1]
        if (team == 'unknown' and self.last['candidate_track_id'] is not None
                and self._motion['supported'] and current is not None and not current.get('gap')
                and self.last['candidate_track_id'] == current['key'][0]):
            team = current['key'][1]
            self.counts['unknown'] -= 1
            self.counts[team] += 1
            self.confirmed, self.confirmed_at = current['key'], self.frame
            self.last.update(team=team, track_id=current['key'][0], reason='controlled',
                             confirmation_frames=self._motion['frames'])
            recovered = True
        if current is not None and not current.get('gap') and (self._used_extension or recovered) and team != 'unknown':
            self._temporal_owner = current['key']
        self.last.update(temporal_policy=TEMPORAL_CONTROL_PROFILE['version'],
                         temporal_extension=self._used_extension,
                         temporal_confirmation_recovered=recovered,
                         temporal_motion=deepcopy(self._motion))
        return team, {key: self.counts[key] for key in ('team_a', 'team_b', 'unknown')}
