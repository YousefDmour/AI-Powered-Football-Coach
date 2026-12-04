"""Causal estimate of visible foot control, distinct from official team possession."""
from collections import Counter, deque
import math

TEAMS = ('team_a', 'team_b')


class Possession:
    def __init__(self, fps):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('fps must be finite and positive')
        self.required = max(3, math.ceil(.12 * fps))
        self.window = max(self.required, math.ceil(.24 * fps))
        self.evidence = deque(maxlen=self.window)
        self.frame = -1
        self.confirmed = None
        self.confirmed_at = -self.window
        self.previous = None
        self.streak = 0
        self.counts = Counter()
        self.last = {}

    def update(self, ball, players, cut=False):
        self.frame += 1
        if cut:
            self.previous, self.streak = None, 0
            self.evidence.clear()
            self.confirmed = None
        # A slightly wider release radius prevents confirmed control flicker.
        # It never acquires a new player and never bridges a missing ball.
        retained = self.confirmed if self.frame-self.confirmed_at < self.window else None
        evidence = self.assess(ball, players, retained)
        candidate = evidence.pop('candidate')
        self.streak = self.streak + 1 if candidate and candidate == self.previous else int(bool(candidate))
        self.previous = candidate
        if candidate and any(item and item != candidate for item in self.evidence):
            self.evidence.clear()
            self.confirmed = None
        self.evidence.append(candidate)
        support = sum(item == candidate for item in self.evidence) if candidate else 0
        team = candidate[1] if candidate and support >= self.required else 'unknown'
        if team != 'unknown':
            self.confirmed, self.confirmed_at = candidate, self.frame
        if candidate:
            evidence['reason'] = 'controlled' if team != 'unknown' else 'confirming'
        self.counts[team] += 1
        self.last = dict(team=team, track_id=candidate[0] if team != 'unknown' else None,
                         candidate_track_id=candidate[0] if candidate else None,
                         confirmation_frames=support, **evidence)
        return team, {key: self.counts[key] for key in (*TEAMS, 'unknown')}

    @staticmethod
    def assess(ball, players, retained=None):
        def result(reason, candidate=None, distance=None):
            return dict(candidate=candidate, reason=reason, distance_ratio=distance)
        if ball is None:
            return result('ball_missing')
        try:
            bx, by = float(ball['x']), float(ball['y'])
        except (KeyError, TypeError, ValueError):
            return result('ball_invalid')
        if not all(map(math.isfinite, (bx, by))) or min(bx, by) < 0:
            return result('ball_invalid')
        ranked = []
        for row in players:
            try:
                left, top, right, bottom = (float(row[key]) for key in ('x1','y1','x2','y2'))
            except (KeyError, ValueError, TypeError):
                continue
            height = bottom - top
            if height <= 0 or right <= left or not all(map(math.isfinite, (left,top,right,bottom))):
                continue
            distance = math.hypot(bx-min(right, max(left, bx)), by-bottom) / height
            ranked.append((distance, row))
        ranked.sort(key=lambda item: item[0])
        if not ranked:
            return result('players_missing')
        distance, row = ranked[0]
        track, team = row.get('track_id'), row.get('team')
        limit = .35 if retained and (track, team) == retained else .23
        if distance > limit:
            return result('ball_away_from_feet', distance=distance)
        # Include rivals just outside the acquisition radius; they still contest control.
        if any(p.get('team') != team and gap <= distance+.10 for gap, p in ranked[1:]):
            return result('contested', distance=distance)
        if not track or team not in TEAMS:
            return result('player_team_unknown', distance=distance)
        try:
            blue, white = float(row.get('blue') or 0), float(row.get('white') or 0)
        except (TypeError, ValueError):
            blue = white = 0
        if blue >= .12 and white >= .30:
            return result('mixed_shirts', distance=distance)
        if row.get('control_context') == 'contested':
            return result('context_contested', distance=distance)
        raw = row.get('raw_team')
        if raw in TEAMS and raw != team:
            return result('team_conflict', distance=distance)
        return result('candidate', (track, team), distance)

    @staticmethod
    def closest(ball, players):
        return Possession.assess(ball, players)['candidate']
