"""One bounded anchor-continuity hypothesis; no independent owner acquisition.

An independent standard Possession shadow always owns the final output whenever
it assigns a current owner. Only its standard confirmations create or renew an
anchor. A measured-motion extension can retain that exact owner for at most 1.2s
from the last standard confirmation; extension frames never renew this clock.

This fourth explicit development hypothesis retains frozen V2 geometric/camera
helpers, but does not use V2 output or contact fast acquisition. Constants below
were stated before the first V4 comparison; no sweep or holdout inspection
selected them. Synthetic guards cannot establish actual action or game accuracy.
"""
from collections import deque
from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path

from vision.possession import Possession, TEAMS
from vision.temporal_control import TemporalPossession, _assess_radius, _camera


# Frozen before the first V4 development comparison; one continuity hypothesis.
CONTINUITY_CONTROL_PROFILE = {
    'schema': 'temporal_visible_control023',
    'version': 'standard_confirmed_owner_continuity_v4',
    'provenance': 'one anchored continuity hypothesis after V1/V2/V3 development review; no holdout inspection',
    'output_priority': ['independent_baseline_current_owner', 'exact_standard_confirmed_anchor_continuity'],
    'anchor_source': 'only standard current-owner confirmations; extensions never create or renew anchors',
    'maximum_anchor_age_seconds': 1.20,
    'current_assignment_radius': .50,
    'motion_observations': 3,
    'history_seconds': .24,
    'maximum_gap_seconds': .08,
    'maximum_relative_step_heights': .16,
    'maximum_net_relative_drift_heights': .25,
    'minimum_corrected_ball_path_heights': .08,
    'minimum_corrected_player_path_heights': .04,
    'minimum_direction_alignment': .50,
    'minimum_ball_player_path_ratio': .40,
    'maximum_ball_player_path_ratio': 2.50,
    'camera_estimate': 'frozen V2 strict-majority same-track similarity compensation',
    'net_relative_drift': 'transport first ball/foot through trusted step cameras and compare with current endpoints',
    'observation_policy': 'three most recent actual current/past same-owner V2 observations within the history bound',
    'missing_ball_policy': 'never emit; retain measured history only across bounded gaps without a known owner veto',
    'reset_policy': 'cut, expiry, known rival/team/context/mixed veto, duplicate owner, or a measured different nearest owner',
    'counts': 'one own-counter increment per final emitted frame',
}


class ConfirmedOwnerPossession(Possession):
    """Preserve standard assignments, then cautiously retain their exact owner."""

    def __init__(self, fps):
        super().__init__(fps)
        self._baseline = Possession(fps)
        self._maximum_anchor_age_frames = math.floor(
            CONTINUITY_CONTROL_PROFILE['maximum_anchor_age_seconds']*fps+1e-9)
        self._maximum_history_frames = math.floor(
            CONTINUITY_CONTROL_PROFILE['history_seconds']*fps+1e-9)
        self._maximum_gap_frames = math.floor(
            CONTINUITY_CONTROL_PROFILE['maximum_gap_seconds']*fps+1e-9)
        self.motion_history = deque(maxlen=max(1, self._maximum_history_frames+1))
        self._anchor = None
        self._anchor_frame = None

    @staticmethod
    def policy_dependencies():
        return [Path(__file__).with_name('possession.py'),
                Path(__file__).with_name('temporal_control.py')]

    @staticmethod
    def profile():
        profile = deepcopy(CONTINUITY_CONTROL_PROFILE)
        profile['composed_temporal_profile'] = TemporalPossession.profile()
        profile['dependency_module_sha256'] = {
            'vision/'+path.name: sha256(path.read_bytes()).hexdigest()
            for path in ConfirmedOwnerPossession.policy_dependencies()}
        return profile

    @staticmethod
    def _owner_veto(rows, key):
        owners = [row for row in rows if row.get('track_id') == key[0]]
        if len(owners) > 1:
            return True
        if not owners:
            return False
        owner = owners[0]
        try:
            blue, white = float(owner.get('blue') or 0), float(owner.get('white') or 0)
        except (TypeError, ValueError):
            blue = white = 0
        return (owner.get('team') != key[1]
                or owner.get('control_context') == 'contested'
                or (blue >= .12 and white >= .30)
                or (owner.get('raw_team') in TEAMS
                    and owner.get('raw_team') != owner.get('team')))

    def _clear_anchor(self):
        self._anchor = self._anchor_frame = None
        self.motion_history.clear()

    def _motion_evidence(self):
        if self._anchor is None:
            return {'supported': False, 'reason': 'standard_anchor_missing', 'frames': 0, 'gaps': 0}
        current = self.motion_history[-1]
        if current is None or current.get('gap') or current['key'] != self._anchor:
            return {'supported': False, 'reason': 'current_motion_measurement_missing', 'frames': 0, 'gaps': 0}
        episode, gaps = [], 0
        for item in reversed(self.motion_history):
            if item is None or self.frame-item['frame'] > self._maximum_history_frames:
                break
            if item.get('gap'):
                if self._owner_veto(item.get('rows', ()), self._anchor):
                    break
                gaps += 1
                if gaps > self._maximum_gap_frames:
                    break
                continue
            if item['key'] != self._anchor:
                break
            episode.append(item)
            if len(episode) == CONTINUITY_CONTROL_PROFILE['motion_observations']:
                break
        episode.reverse()
        result = {'supported': False, 'reason': 'motion_history_short', 'frames': len(episode),
                  'gaps': min(gaps, self._maximum_gap_frames)}
        if len(episode) < CONTINUITY_CONTROL_PROFILE['motion_observations']:
            return result

        ball_path = player_path = relative_path = alignment_numerator = alignment_denominator = 0.
        transported_ball, transported_foot = episode[0]['ball'], episode[0]['foot'][:2]
        for previous, current in zip(episode, episode[1:]):
            height = (previous['foot'][2]+current['foot'][2])/2
            camera = _camera(previous, current, self._anchor[0], height)
            if camera is None:
                return {**result, 'reason': 'camera_motion_unresolved'}
            prior_ball, prior_foot = camera(previous['ball']), camera(previous['foot'])
            ball_delta = tuple((current['ball'][i]-prior_ball[i])/height for i in range(2))
            foot_delta = tuple((current['foot'][i]-prior_foot[i])/height for i in range(2))
            residual = math.dist(ball_delta, foot_delta)
            if residual > CONTINUITY_CONTROL_PROFILE['maximum_relative_step_heights']:
                return {**result, 'reason': 'ball_player_departure'}
            ball_step, foot_step = math.hypot(*ball_delta), math.hypot(*foot_delta)
            ball_path += ball_step
            player_path += foot_step
            relative_path += residual  # diagnostic only; net drift is the gate.
            alignment_numerator += sum(x*y for x, y in zip(ball_delta, foot_delta))
            alignment_denominator += ball_step*foot_step
            transported_ball, transported_foot = camera(transported_ball), camera(transported_foot)
        height = (episode[0]['foot'][2]+episode[-1]['foot'][2])/2
        current = episode[-1]
        net_ball = tuple((current['ball'][i]-transported_ball[i])/height for i in range(2))
        net_foot = tuple((current['foot'][i]-transported_foot[i])/height for i in range(2))
        net_relative = math.dist(net_ball, net_foot)
        result.update(ball_path_heights=ball_path, player_path_heights=player_path,
                      relative_path_heights=relative_path, net_relative_drift_heights=net_relative)
        if (ball_path < CONTINUITY_CONTROL_PROFILE['minimum_corrected_ball_path_heights']
                or player_path < CONTINUITY_CONTROL_PROFILE['minimum_corrected_player_path_heights']):
            return {**result, 'reason': 'insufficient_independent_motion'}
        if net_relative > CONTINUITY_CONTROL_PROFILE['maximum_net_relative_drift_heights']:
            return {**result, 'reason': 'ball_player_net_departure'}
        ratio = ball_path/player_path
        alignment = alignment_numerator/alignment_denominator if alignment_denominator else -1.
        if (not CONTINUITY_CONTROL_PROFILE['minimum_ball_player_path_ratio'] <= ratio
                <= CONTINUITY_CONTROL_PROFILE['maximum_ball_player_path_ratio']
                or alignment < CONTINUITY_CONTROL_PROFILE['minimum_direction_alignment']):
            return {**result, 'reason': 'ball_player_motion_inconsistent'}
        return {**result, 'supported': True, 'reason': 'measured_anchored_joint_motion',
                'direction_alignment': alignment, 'ball_player_path_ratio': ratio}

    def update(self, ball, players, cut=False):
        players = list(players)
        self.frame += 1
        baseline_team, _ = self._baseline.update(ball, players, cut=cut)
        if cut:
            self._clear_anchor()
        if baseline_team in TEAMS:
            standard_owner = (self._baseline.last['track_id'], baseline_team)
            # Preserve the baseline verdict below, but never let an ambiguous or
            # vetoed owner row create/renew a continuity anchor.
            if self._owner_veto(players, standard_owner):
                self._clear_anchor()
            else:
                self._anchor = standard_owner
                self._anchor_frame = self.frame
        elif self._anchor is not None:
            assessed = _assess_radius(ball, players, math.inf)
            hard_veto = assessed['reason'] in {
                'contested', 'player_team_unknown', 'mixed_shirts', 'context_contested', 'team_conflict'}
            different_owner = assessed['candidate'] is not None and assessed['candidate'] != self._anchor
            if (self.frame-self._anchor_frame > self._maximum_anchor_age_frames
                    or self._owner_veto(players, self._anchor) or hard_veto or different_owner):
                self._clear_anchor()
        observation = TemporalPossession._observe(ball, players)
        if observation is not None:
            observation['frame'] = self.frame
        self.motion_history.append(observation)
        motion = self._motion_evidence()
        last = deepcopy(self._baseline.last)
        team, source = baseline_team, 'baseline' if baseline_team in TEAMS else 'unknown'
        if team == 'unknown' and self._anchor is not None and motion['supported']:
            current = _assess_radius(ball, players, CONTINUITY_CONTROL_PROFILE['current_assignment_radius'])
            if current['candidate'] == self._anchor:
                team, source = self._anchor[1], 'continuity'
                last.update(team=team, track_id=self._anchor[0], candidate_track_id=self._anchor[0],
                            reason='controlled', distance_ratio=current['distance_ratio'],
                            confirmation_frames=motion['frames'])
        self.counts[team] += 1
        self.last = last
        self.last.update(control_policy=CONTINUITY_CONTROL_PROFILE['version'], control_source=source,
                         continuity_extension=source == 'continuity', continuity_evidence=deepcopy(motion),
                         baseline_shadow_team=baseline_team,
                         baseline_shadow_track_id=self._baseline.last['track_id'],
                         anchor_track_id=self._anchor[0] if self._anchor else None,
                         anchor_team=self._anchor[1] if self._anchor else None,
                         anchor_age_frames=self.frame-self._anchor_frame if self._anchor else None)
        if team in TEAMS:
            self.confirmed = (self.last['track_id'], team)
            self.confirmed_at = self.frame
        return team, {key: self.counts[key] for key in (*TEAMS, 'unknown')}
