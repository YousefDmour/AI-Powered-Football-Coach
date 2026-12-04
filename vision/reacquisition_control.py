"""Experimental post-gap separation veto around the unchanged V4 shadow.

Only a current baseline assignment relying on its wider retained radius can be
withheld. The predicate uses two actual image-space radial measurements of the
same owner; it is neither a velocity estimate nor evidence of physical contact.
Fresh narrow-radius acquisition and V4 motion continuity are preserved.
"""
from copy import deepcopy
import hashlib
import math
from pathlib import Path

from vision.continuity_control import ConfirmedOwnerPossession
from vision.possession import Possession, TEAMS
from vision.temporal_control import _geometry


REACQUISITION_CONTROL_PROFILE = {
    'schema': 'guarded_visible_control025',
    'version': 'postgap_retained_radius_separation_v3',
    'provenance': 'narrow conceptual revision after V2 supported-frame audit; new validation labels and results not inspected',
    'shadow': 'unchanged standard-confirmed-owner continuity V4',
    'assignment_policy': 'only preserve or abstain the exact current shadow owner',
    'maximum_postgap_observations': 2,
    'maximum_reference_age_seconds': .24,
    'minimum_radial_distance_increase': .16,
    'constant_sources': 'existing023 three-observation warmup, .24s history and .16 normalized separation conventions',
    'eligible_source': 'baseline current owner only; preserve V4 continuity',
    'eligible_current_geometry': 'fresh unretained Possession.assess rejects only ball_away_from_feet',
    'reference': 'last actual pre-gap ball plus unique valid same-track same-team person',
    'radial_metric': 'exact Possession.assess single-owner ball-to-foot-box distance divided by box height',
    'positive_evidence_only': 'no veto when reference, owner or geometry is unavailable',
    'cut_policy': 'clear reference and gap history',
    'velocity_or_camera_filter': 'none',
    'veto_lifetime': 'current frame only; no cooldown, owner creation or shadow mutation',
    'limits': 'image-space geometry does not establish contact or official possession',
}


class ReacquisitionControl(Possession):
    """A bounded post-gap output filter with independent final counters."""

    def __init__(self, fps):
        super().__init__(fps)
        self._shadow = ConfirmedOwnerPossession(fps)
        self._maximum_reference_age = math.floor(.24 * fps + 1e-9)
        self._last_measurement = None
        self._gap_reference = None
        self._in_gap = False
        self._postgap_observations = 0

    @staticmethod
    def policy_dependencies():
        directory = Path(__file__).parent
        return [directory / name for name in
                ('continuity_control.py', 'possession.py', 'temporal_control.py')]

    @staticmethod
    def profile():
        profile = deepcopy(REACQUISITION_CONTROL_PROFILE)
        profile['composed_shadow_profile'] = ConfirmedOwnerPossession.profile()
        profile['dependency_module_sha256'] = {
            'vision/' + path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in ReacquisitionControl.policy_dependencies()}
        return profile

    def _measurement(self, ball, players):
        if ball is None:
            return None
        try:
            point = {key: float(ball[key]) for key in ('x', 'y')}
        except (KeyError, TypeError, ValueError):
            return None
        if not all(math.isfinite(value) and value >= 0 for value in point.values()):
            return None
        return {'ball': point, 'players': deepcopy(players), 'frame': self.frame}

    @staticmethod
    def _owner(measurement, owner, team):
        if measurement is None:
            return None
        matches = [row for row in measurement['players'] if row.get('track_id') == owner]
        if len(matches) != 1 or matches[0].get('team') != team or _geometry(matches[0]) is None:
            return None
        return matches[0]

    def _evidence(self, measurement, shadow):
        reference = self._gap_reference
        age = self.frame - reference['frame'] if reference is not None else None
        result = {'available': False, 'veto': False,
                  'reason': 'no_pending_gap_reference',
                  'postgap_observation': self._postgap_observations,
                  'reference_age_frames': age}
        if reference is None or measurement is None:
            return result
        if age > self._maximum_reference_age:
            return {**result, 'reason': 'pregap_reference_expired'}
        if not 1 <= self._postgap_observations <= 2:
            return {**result, 'reason': 'postgap_window_expired'}
        team, owner = shadow['team'], shadow.get('track_id')
        if team not in TEAMS or shadow.get('control_source') != 'baseline':
            return {**result, 'reason': 'preserve_nonbaseline_shadow'}
        fresh = Possession.assess(measurement['ball'], measurement['players'])
        if fresh['reason'] != 'ball_away_from_feet':
            return {**result, 'reason': 'preserve_fresh_current_assessment'}
        prior_owner, current_owner = self._owner(reference, owner, team), self._owner(measurement, owner, team)
        if prior_owner is None or current_owner is None:
            return {**result, 'reason': 'same_owner_reference_unavailable'}
        before = Possession.assess(reference['ball'], [prior_owner])['distance_ratio']
        after = Possession.assess(measurement['ball'], [current_owner])['distance_ratio']
        if before is None or after is None:
            return {**result, 'reason': 'radial_geometry_unavailable'}
        increase = after - before
        veto = increase > REACQUISITION_CONTROL_PROFILE['minimum_radial_distance_increase']
        return {**result, 'available': True, 'veto': veto,
                'reason': 'postgap_ball_separation' if veto else 'radial_increase_within_bound',
                'pregap_distance_ratio': before, 'current_distance_ratio': after,
                'radial_distance_increase': increase}

    def update(self, ball, players, cut=False):
        players = list(players)
        self.frame += 1
        shadow_team, _ = self._shadow.update(ball, players, cut=cut)
        measurement = self._measurement(ball, players)
        if cut:
            self._last_measurement = self._gap_reference = None
            self._in_gap = False
            self._postgap_observations = 0
        if measurement is None:
            if not self._in_gap:
                self._gap_reference = self._last_measurement
            self._in_gap = True
            self._postgap_observations = 0
        elif self._in_gap:
            self._in_gap = False
            self._postgap_observations = 1
        elif self._gap_reference is not None:
            self._postgap_observations += 1
        evidence = self._evidence(measurement, self._shadow.last)
        if (self._gap_reference is not None and
                (self.frame - self._gap_reference['frame'] > self._maximum_reference_age
                 or self._postgap_observations >= 2 and measurement is not None)):
            # The second current observation can use the reference once, then it
            # expires before a third observation. A newer gap starts a new pair.
            self._gap_reference = None
            self._postgap_observations = 0
        if measurement is not None:
            self._last_measurement = measurement
        last = deepcopy(self._shadow.last)
        team, owner = shadow_team, last.get('track_id')
        if evidence['veto']:
            team = 'unknown'
            last.update(team=team, track_id=None, reason='postgap_ball_separation',
                        control_source='guard_abstention', continuity_extension=False)
        self.counts[team] += 1
        self.last = last
        self.last.update(control_policy=REACQUISITION_CONTROL_PROFILE['version'],
                         guarded_shadow_team=shadow_team, guarded_shadow_track_id=owner,
                         guard_abstained=evidence['veto'],
                         guard_reason='postgap_ball_separation' if evidence['veto'] else None,
                         reacquisition_evidence=evidence)
        if team in TEAMS:
            self.confirmed = (self.last['track_id'], team)
            self.confirmed_at = self.frame
        return team, {key: self.counts[key] for key in (*TEAMS, 'unknown')}
