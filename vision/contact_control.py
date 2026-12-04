"""Third explicit development hypothesis: bounded moving contact confirmation.

This opt-in composition preserves every current owner emitted by an independent
baseline shadow. Frozen V2 motion additions are considered only when that shadow
is unknown. A separate two-measurement contact event can confirm a moving ball
very close to the same person's feet; it does not relax ordinary acquisition or
reuse a missing current ball. No development comparison, holdout labels or model
results selected the constants below.

Proximity plus a small measured displacement cannot establish an action, live
play, player identity, or accuracy. Static waiting retains the baseline's existing
semantics and receives no fast contact confirmation.
"""
from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path

from vision.possession import Possession, TEAMS
from vision.temporal_control import TemporalPossession, _camera


# Frozen before the first V3 development comparison; no parameter sweep.
CONTACT_CONTROL_PROFILE = {
    'schema': 'temporal_visible_control023',
    'version': 'moving_strong_contact_shadow_v3',
    'provenance': 'third explicit development hypothesis after V1/V2 failed the adoption gate; no holdout inspection',
    'output_priority': ['baseline_current_owner', 'v2_motion_when_baseline_unknown',
                        'moving_strong_contact_when_both_unknown'],
    'minimum_contact_observations': 2,
    'maximum_contact_distance_heights': .16,
    'maximum_measurement_span_seconds': .12,
    'minimum_corrected_ball_step_heights': .02,
    'maximum_relative_ball_foot_step_heights': .08,
    'camera_estimate': 'require frozen V2 strict-majority same-track similarity compensation',
    'measured_noncontact_policy': 'reset the contact episode',
    'missing_ball_policy': 'never emit; retain earlier actual contact only within the time bound and without owner veto',
    'cuts_and_vetoes': 'reset contact episode; duplicate gap owner fails closed',
    'stationary_waiting': 'no fast contact confirmation; baseline semantic limitation remains',
    'counts': 'one own-counter increment per final emitted frame',
}


class ContactTemporalPossession(Possession):
    """Baseline-priority composition with the existing update/last/counts contract."""

    def __init__(self, fps):
        super().__init__(fps)
        self._baseline = Possession(fps)
        self._temporal = TemporalPossession(fps)
        self._maximum_contact_span_frames = math.floor(
            CONTACT_CONTROL_PROFILE['maximum_measurement_span_seconds']*fps+1e-9)
        self._contact_previous = None

    @staticmethod
    def policy_dependencies():
        """Code dependencies whose changes must change candidate provenance."""
        return [Path(__file__).with_name('possession.py'),
                Path(__file__).with_name('temporal_control.py')]

    @staticmethod
    def profile():
        profile = deepcopy(CONTACT_CONTROL_PROFILE)
        profile['composed_temporal_profile'] = TemporalPossession.profile()
        profile['dependency_module_sha256'] = {
            'vision/'+path.name: sha256(path.read_bytes()).hexdigest()
            for path in ContactTemporalPossession.policy_dependencies()}
        return profile

    @staticmethod
    def _gap_owner_veto(players, key):
        owners = [row for row in players if row.get('track_id') == key[0]]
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

    def _contact_event(self, ball, players, cut):
        if cut:
            self._contact_previous = None
        previous = self._contact_previous
        if ball is None:
            if (previous is not None
                    and (self.frame-previous['frame'] > self._maximum_contact_span_frames
                         or self._gap_owner_veto(players, previous['key']))):
                self._contact_previous = None
            return {'supported': False, 'reason': 'current_contact_ball_missing'}

        assessed = Possession.assess(ball, players)
        if (assessed['candidate'] is None
                or assessed['distance_ratio'] > CONTACT_CONTROL_PROFILE['maximum_contact_distance_heights']):
            self._contact_previous = None
            return {'supported': False, 'reason': assessed['reason'] if assessed['candidate'] is None
                    else 'outside_strong_contact'}
        current = TemporalPossession._observe(ball, players)
        if current is None or current.get('gap'):
            self._contact_previous = None
            return {'supported': False, 'reason': 'contact_identity_unresolved'}
        current['frame'] = self.frame
        self._contact_previous = current
        if (previous is None or previous['key'] != current['key']
                or not 1 <= self.frame-previous['frame'] <= self._maximum_contact_span_frames):
            return {'supported': False, 'reason': 'contact_history_short', 'observations': 1}

        result = {'supported': False, 'reason': 'contact_camera_unresolved', 'observations': 2,
                  'span_frames': self.frame-previous['frame']}
        height = (previous['foot'][2]+current['foot'][2])/2
        camera = _camera(previous, current, current['key'][0], height)
        if camera is None:
            return result
        prior_ball, prior_foot = camera(previous['ball']), camera(previous['foot'])
        ball_delta = tuple((current['ball'][i]-prior_ball[i])/height for i in range(2))
        foot_delta = tuple((current['foot'][i]-prior_foot[i])/height for i in range(2))
        ball_step = math.hypot(*ball_delta)
        relative_step = math.dist(ball_delta, foot_delta)
        result.update(corrected_ball_step_heights=ball_step,
                      relative_ball_foot_step_heights=relative_step)
        if relative_step > CONTACT_CONTROL_PROFILE['maximum_relative_ball_foot_step_heights']:
            return {**result, 'reason': 'contact_ball_player_departure'}
        if ball_step < CONTACT_CONTROL_PROFILE['minimum_corrected_ball_step_heights']:
            return {**result, 'reason': 'contact_ball_motion_insufficient'}
        return {**result, 'supported': True, 'reason': 'two_measured_moving_contacts',
                'candidate_track_id': current['key'][0], 'candidate_team': current['key'][1]}

    def update(self, ball, players, cut=False):
        players = list(players)
        self.frame += 1
        baseline_team, _ = self._baseline.update(ball, players, cut=cut)
        temporal_team, _ = self._temporal.update(ball, players, cut=cut)
        contact = self._contact_event(ball, players, cut)
        last = deepcopy(self._temporal.last)
        source = 'unknown'
        team = 'unknown'
        if baseline_team in TEAMS:
            team, source = baseline_team, 'baseline'
            last = deepcopy(self._baseline.last)
        elif temporal_team in TEAMS:
            team, source = temporal_team, 'temporal'
        elif contact['supported']:
            team, source = contact['candidate_team'], 'contact'
            last.update(team=team, track_id=contact['candidate_track_id'],
                        candidate_track_id=contact['candidate_track_id'], reason='controlled',
                        confirmation_frames=contact['observations'])
        self.counts[team] += 1
        self.last = last
        self.last.update(control_policy=CONTACT_CONTROL_PROFILE['version'], control_source=source,
                         contact_extension=source == 'contact', contact_evidence=deepcopy(contact),
                         baseline_shadow_team=baseline_team,
                         baseline_shadow_track_id=self._baseline.last['track_id'])
        if team in TEAMS:
            self.confirmed = (self.last['track_id'], team)
            self.confirmed_at = self.frame
        return team, {key: self.counts[key] for key in (*TEAMS, 'unknown')}
