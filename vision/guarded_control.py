"""Experimental measurement rearming around the frozen V4 controller.

This V2 candidate never acquires a player or changes the shadow controller's
anchors. It can only withhold its current assignment until three consecutive
valid measured ball frames have followed a gap, invalid observation or cut.
V1's velocity veto was rejected because a preceding detector jump could remove
correct control. V2 deliberately performs no ball-velocity filtering. These
synthetic guards do not establish contact or official possession accuracy.
"""
from copy import deepcopy
import hashlib
import math
from pathlib import Path

from vision.continuity_control import ConfirmedOwnerPossession
from vision.possession import Possession, TEAMS
from vision.temporal_control import _geometry


GUARDED_CONTROL_PROFILE = {
    'schema': 'guarded_visible_control025',
    'version': 'consecutive_measurement_rearm_v2',
    'provenance': 'conceptual V1 simplification after detector-jump regression; no new validation outputs inspected',
    'shadow': 'unchanged standard-confirmed-owner continuity V4',
    'assignment_policy': 'only preserve or abstain an exact current shadow owner',
    'minimum_consecutive_measured_ball_frames': 3,
    'velocity_filter': 'none; rejected V1 departure veto removed entirely',
    'current_owner': 'one unique current person with valid box geometry',
    'gap_or_invalid_or_cut': 'reset measurement run; cut current frame counts as first',
    'veto_lifetime': 'current frame only; no extra cooldown and no shadow mutation',
}


class GuardedControl(Possession):
    """An output filter with its own final counters and an unchanged V4 shadow."""

    def __init__(self, fps):
        super().__init__(fps)
        self._shadow = ConfirmedOwnerPossession(fps)
        self._measured_run = 0

    @staticmethod
    def policy_dependencies():
        directory = Path(__file__).parent
        return [directory / name for name in
                ('continuity_control.py', 'possession.py', 'temporal_control.py')]

    @staticmethod
    def profile():
        profile = deepcopy(GUARDED_CONTROL_PROFILE)
        profile['composed_shadow_profile'] = ConfirmedOwnerPossession.profile()
        profile['dependency_module_sha256'] = {
            'vision/' + path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in GuardedControl.policy_dependencies()}
        return profile

    @staticmethod
    def _measurement(ball, players):
        if ball is None:
            return None
        try:
            point = tuple(float(ball[key]) for key in ('x', 'y'))
        except (KeyError, TypeError, ValueError):
            return None
        if not all(math.isfinite(value) and value >= 0 for value in point):
            return None
        people, duplicates = {}, set()
        for row in players:
            track = row.get('track_id')
            geometry = _geometry(row)
            if not track or geometry is None:
                continue
            if track in people:
                duplicates.add(track)
            people[track] = geometry
        for track in duplicates:
            people.pop(track, None)
        return {'ball': point, 'people': people}

    def update(self, ball, players, cut=False):
        players = list(players)
        self.frame += 1
        shadow_team, _ = self._shadow.update(ball, players, cut=cut)
        measurement = self._measurement(ball, players)
        if cut:
            self._measured_run = 0
        self._measured_run = self._measured_run + 1 if measurement is not None else 0
        last = deepcopy(self._shadow.last)
        team, owner = shadow_team, last.get('track_id')
        veto = None
        if team in TEAMS:
            if self._measured_run < GUARDED_CONTROL_PROFILE['minimum_consecutive_measured_ball_frames']:
                veto = 'consecutive_ball_measurements_required'
            elif measurement is None or owner not in measurement['people']:
                # No unique valid current physical person can support emission.
                veto = 'current_owner_geometry_unresolved'
        if veto is not None:
            team = 'unknown'
            last.update(team=team, track_id=None, reason=veto,
                        control_source='guard_abstention', continuity_extension=False)
        self.counts[team] += 1
        self.last = last
        self.last.update(control_policy=GUARDED_CONTROL_PROFILE['version'],
                         guarded_shadow_team=shadow_team,
                         guarded_shadow_track_id=owner,
                         guard_abstained=veto is not None,
                         guard_reason=veto,
                         consecutive_measured_ball_frames=self._measured_run)
        if team in TEAMS:
            self.confirmed = (self.last['track_id'], team)
            self.confirmed_at = self.frame
        return team, {key: self.counts[key] for key in (*TEAMS, 'unknown')}
