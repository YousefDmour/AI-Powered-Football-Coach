import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import pytest

from live import dashboard
from live.dashboard import DashboardSession, handler_for
from tests.test_live import event


def test_dashboard_clock_pause_speed_reset_and_export_state():
    now = [0.0]
    session = DashboardSession([event(1, 0), event(2, 10), event(3, 30)], clock=lambda: now[0])
    first = session.snapshot()
    assert first["paused"]
    assert first["statistics"]["events_processed"] == 1
    now[0] = 100
    assert session.snapshot()["statistics"]["events_processed"] == 1
    session.control("speed", 1)
    session.control("play")
    now[0] = 109
    assert session.snapshot()["statistics"]["events_processed"] == 1
    now[0] = 110
    assert session.control("pause")["statistics"]["events_processed"] == 2
    now[0] = 200
    assert session.snapshot()["statistics"]["events_processed"] == 2
    session.control("speed", 60)
    session.control("play")
    now[0] = 201
    assert session.snapshot()["completed"]
    reset = session.control("reset")
    assert reset["run_id"] != first["run_id"]
    assert reset["paused"] and reset["alerts"] == []
    assert reset["statistics"]["events_processed"] == 1


@pytest.mark.parametrize("speed", [0, -1, 601, float("nan"), "60", True])
def test_bad_speed_does_not_change_session(speed):
    session = DashboardSession([event(1, 0)], clock=lambda: 0)
    before = session.snapshot()
    with pytest.raises(ValueError):
        session.control("speed", speed)
    assert session.snapshot() == before


def test_dashboard_alerts_persist_between_polls_and_clear_on_reset():
    now = [0]
    session = DashboardSession([event(i, i) for i in range(21)], clock=lambda: now[0])
    session.control("play")
    now[0] = 1
    result = session.snapshot()
    assert len(result["alerts"]) == 1
    assert result["alerts"][0]["attempted"] == 20
    assert session.snapshot()["alerts"] == result["alerts"]
    assert session.control("reset")["alerts"] == []


def test_http_assets_controls_export_and_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "VISION_BUNDLE", tmp_path)
    (tmp_path / "clip.webm").write_bytes(b"0123456789")
    session = DashboardSession([event(1, 0), event(2, 600)], clock=lambda: 0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(session))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        for path, expected in [("/", b'lang="ar"'), ("/app.js", b"renderAlerts"), ("/style.css", b"@media")]:
            connection.request("GET", path)
            response = connection.getresponse()
            assert response.status == 200
            assert expected in response.read()
        connection.request("GET", "/vision")
        response = connection.getresponse()
        assert response.status == 200 and b'id="vision-video"' in response.read()
        connection.request("GET", "/vision/data.json")
        response = connection.getresponse()
        assert response.status == 404
        response.read()
        for request, content_range, expected in (
            ("bytes=2-4", "bytes 2-4/10", b"234"),
            ("bytes=-2", "bytes 8-9/10", b"89"),
        ):
            connection.request("GET", "/vision/clip.webm", headers={"Range": request})
            response = connection.getresponse()
            assert response.status == 206
            assert response.getheader("Content-Range") == content_range
            assert response.read() == expected
        connection.request("GET", "/vision/clip.webm", headers={"Range": "bytes=12-"})
        response = connection.getresponse()
        assert response.status == 416 and response.getheader("Content-Range") == "bytes */10"
        response.read()
        connection.request("POST", "/api/control", json.dumps({"action": "play"}))
        response = connection.getresponse()
        assert response.status == 200
        assert not json.loads(response.read())["paused"]
        connection.request("GET", "/api/export")
        response = connection.getresponse()
        assert "attachment" in response.getheader("Content-Disposition")
        assert json.loads(response.read())["statistics"]["events_processed"] == 1
        connection.request("POST", "/api/control", '{"action":"speed","speed":0}')
        response = connection.getresponse()
        assert response.status == 400
        response.read()
        connection.request("POST", "/api/control", '{"action":"pause"}', {"Origin": "https://example.com"})
        response = connection.getresponse()
        assert response.status == 403
        response.read()
        connection.request("GET", "/../project_paths.py")
        response = connection.getresponse()
        assert response.status == 404
        response.read()
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def production_dashboard_http(tmp_path):
    video = b'0123456789abcdef'
    data = b'{"fixture":"visible-control"}\n'
    (tmp_path / 'clip.webm').write_bytes(video)
    (tmp_path / 'data.json').write_bytes(data)
    session = DashboardSession([event(1, 0), event(2, 600)], clock=lambda: 0)
    server = dashboard.DashboardHTTPServer(('127.0.0.1', 0), handler_for(session, tmp_path))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, session, video, data
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_production_http11_assets_and_ranges_share_one_persistent_socket(production_dashboard_http):
    server, _, video, data = production_dashboard_http
    connection = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
    connection.connect()
    original_socket = connection.sock
    cases = [
        ('/', {}, 200, (dashboard.ASSETS / 'index.html').read_bytes(), None),
        ('/vision', {}, 200, (dashboard.ASSETS / 'vision.html').read_bytes(), None),
        ('/vision.js', {}, 200, (dashboard.ASSETS / 'vision.js').read_bytes(), None),
        ('/style.css', {}, 200, (dashboard.ASSETS / 'style.css').read_bytes(), None),
        ('/vision/data.json', {}, 200, data, None),
        ('/vision/clip.webm', {'Range': 'bytes=2-5'}, 206, video[2:6], 'bytes 2-5/16'),
        ('/vision/clip.webm', {'Range': 'bytes=-4'}, 206, video[-4:], 'bytes 12-15/16'),
        ('/vision/clip.webm', {'Range': 'bytes=10-'}, 206, video[10:], 'bytes 10-15/16'),
        ('/vision/clip.webm', {'Range': 'bytes=20-'}, 416, b'', 'bytes */16'),
        # A subsequent full response detects any unconsumed range bytes leaking
        # into the next HTTP response on this exact same socket.
        ('/vision/clip.webm', {}, 200, video, None),
        ('/app.js', {}, 200, (dashboard.ASSETS / 'app.js').read_bytes(), None),
    ]
    try:
        for path, headers, status, expected, content_range in cases:
            connection.request('GET', path, headers=headers)
            response = connection.getresponse()
            assert response.version == 11
            assert response.status == status
            assert response.getheader('Content-Length') == str(len(expected))
            assert response.getheader('Content-Range') == content_range
            assert not response.will_close
            assert response.read() == expected
            assert connection.sock is original_socket
    finally:
        connection.close()


@pytest.mark.parametrize('invalid_length', ['4097', 'not-a-number'])
def test_invalid_post_length_closes_socket_and_reconnects_cleanly(production_dashboard_http, invalid_length):
    server, session, _, _ = production_dashboard_http
    connection = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
    connection.connect()
    original_socket = connection.sock
    before = session.snapshot()
    # These bytes deliberately remain unread when the length is invalid. They
    # must not become another request or contaminate a later valid response.
    unread_body = b'{"action":"play"}\r\nGET /unexpected HTTP/1.1\r\nHost: localhost\r\n\r\n'
    try:
        connection.request('POST', '/api/control', body=unread_body,
                           headers={'Content-Length': invalid_length})
        response = connection.getresponse()
        assert response.version == 11 and response.status == 400
        assert response.getheader('Connection').lower() == 'close'
        assert response.will_close
        body = response.read()
        assert response.getheader('Content-Length') == str(len(body))
        assert isinstance(json.loads(body)['error'], str)
        assert connection.sock is None
        assert session.snapshot() == before
        # Reusing HTTPConnection must open a new socket because the rejected
        # request's socket had unread bytes and was explicitly closed.
        connection.request('GET', '/api/state')
        replacement_socket = connection.sock
        assert replacement_socket is not original_socket
        response = connection.getresponse()
        assert response.status == 200 and response.version == 11
        body = response.read()
        assert response.getheader('Content-Length') == str(len(body))
        assert json.loads(body) == json.loads(json.dumps(before))
        assert connection.sock is replacement_socket
    finally:
        connection.close()
