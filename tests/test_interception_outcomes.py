import json

import pytest

from data_layer.player_stats import load_player_stats
from live.engine import MatchState
from live.replay import Replay, load_events
from project_paths import EVENTS_FILE


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        ("Won", 1), ("Success", 1), ("Success In Play", 1), ("Success Out", 1),
        ("Lost", 0), ("Lost In Play", 0), ("Lost Out", 0), ("Unknown", 0),
        (None, 0),
    ],
)
def test_interception_success_requires_a_confirmed_positive_outcome(tmp_path, outcome, expected):
    event = {
        "id": "interception",
        "team": {"name": "Test FC"},
        "player": {"id": 1, "name": "Test Player"},
        "type": {"name": "Interception"},
        "interception": {"outcome": {"name": outcome}} if outcome is not None else {},
    }
    source = tmp_path / "events.json"
    source.write_text(json.dumps([event]), encoding="utf-8")
    player = load_player_stats(source).iloc[0]
    state = MatchState()
    state.apply(event)
    snapshot = state.snapshot()
    assert player["interceptions"] == 1
    assert player["interceptions_won"] == expected
    assert player["defensive_actions_successful"] == expected
    for stats in (snapshot["teams"]["Test FC"], snapshot["recent"]["Test FC"],
                  snapshot["players"][1]):
        assert stats["defensive_actions"] == 1
        assert stats["defensive_actions_successful"] == expected


def test_demo_match_does_not_credit_alaves_lost_in_play_interceptions():
    replay = Replay(load_events(EVENTS_FILE), speed=0)
    replay.advance(0)
    assert replay.finished
    stats = replay.state.snapshot()["teams"]["Deportivo Alav\u00e9s"]
    assert stats["defensive_actions"] == 38
    assert stats["defensive_actions_successful"] == 19

