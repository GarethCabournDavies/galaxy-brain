import base64
import io

import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")
from fastapi.testclient import TestClient  # noqa: E402

from galaxy_brain.export import export  # noqa: E402
from galaxy_brain.model import GalaxyBrain  # noqa: E402
from galaxy_brain.server import create_app  # noqa: E402


def data_url():
    img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse((40, 40, 160, 160), outline=(255, 255, 255, 255), width=10)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture()
def client(tmp_path):
    torch.manual_seed(0)
    export(GalaxyBrain(), tmp_path / "model")  # untrained weights are enough for plumbing tests
    return TestClient(create_app(tmp_path / "model", collect_dir=tmp_path / "drawings"))


def test_submit_reaches_display_and_locks_touchscreen(client):
    with client.websocket_connect("/ws?role=display") as display, client.websocket_connect("/ws?role=draw") as draw:
        assert draw.receive_json() == {"type": "state", "busy": False}
        draw.send_json({"type": "submit", "image": data_url()})
        assert draw.receive_json() == {"type": "state", "busy": True}
        result = display.receive_json()
        assert result["type"] == "result"
        assert len(result["input"]) == 28 and len(result["conv1"]) == 8 and len(result["conv2"]) == 16
        assert [len(d) for d in result["dense"]] == [32, 24, 16, 12] and abs(sum(result["probs"]) - 1) < 1e-3
        display.send_json({"type": "done"})
        assert draw.receive_json() == {"type": "state", "busy": False}


def test_demo_and_collect(client, tmp_path):
    assert client.get("/api/demo").json()["prediction"] in client.get("/api/meta").json()["classes"]
    r = client.post("/api/collect", json={"label": "ring", "image": data_url()})
    assert r.json()["saved"] and r.json()["count"] == 1
    assert client.get("/api/collect/counts").json()["ring"] == 1
    assert client.post("/api/collect/undo").json()["removed"] == "ring"
    assert client.get("/api/collect/counts").json()["ring"] == 0
    assert client.post("/api/collect/undo").status_code == 400
    assert client.post("/api/collect", json={"label": "dog", "image": data_url()}).status_code == 400


def test_pages_served(client):
    for path in ("/", "/display", "/collect", "/static/js/display.js"):
        assert client.get(path).status_code == 200


def test_two_tablets_queue_in_order(client):
    # Messages are read in the order the server sends them; the test client
    # delivers them strictly in that order.
    with client.websocket_connect("/ws?role=display") as display, \
            client.websocket_connect("/ws?role=draw") as a, client.websocket_connect("/ws?role=draw") as b:
        assert a.receive_json()["busy"] is False and b.receive_json()["busy"] is False
        a.send_json({"type": "submit", "image": data_url()})
        assert a.receive_json() == {"type": "state", "busy": True}
        first = display.receive_json()
        assert first["type"] == "result" and first["waiting"] == 0
        b.send_json({"type": "submit", "image": data_url()})
        assert b.receive_json() == {"type": "queue", "ahead": 1}
        display.send_json({"type": "done"})
        assert a.receive_json() == {"type": "state", "busy": False}
        assert b.receive_json() == {"type": "state", "busy": True}  # b's drawing plays next
        assert display.receive_json()["type"] == "result"
        display.send_json({"type": "done"})
        assert b.receive_json() == {"type": "state", "busy": False}


def test_staff_clear_wipes_display_and_plays_next(client):
    # Entering the client runs every websocket on one event loop, as the real server does.
    with client, client.websocket_connect("/ws?role=display") as display, \
            client.websocket_connect("/ws?role=draw") as one, client.websocket_connect("/ws?role=draw") as two:
        one.receive_json()
        two.receive_json()
        one.send_json({"type": "submit", "image": data_url()})
        assert display.receive_json()["type"] == "result"
        assert one.receive_json()["busy"]
        two.send_json({"type": "submit", "image": data_url()})
        assert two.receive_json() == {"type": "queue", "ahead": 1}
        two.send_json({"type": "clear"})
        assert display.receive_json() == {"type": "clear"}
        assert one.receive_json() == {"type": "state", "busy": False}
        assert display.receive_json()["type"] == "result"
        assert two.receive_json()["busy"]


def test_wrong_answer_is_a_suggestion_until_sorted(tmp_path):
    torch.manual_seed(0)
    export(GalaxyBrain(), tmp_path / "model")
    log, sorted_dir = tmp_path / "visitor_log", tmp_path / "visitor_drawings"
    client = TestClient(create_app(tmp_path / "model", visitor_log=log, label_dir=log, labelled_dir=sorted_dir))
    with client.websocket_connect("/ws?role=draw") as draw:
        draw.receive_json()
        draw.send_json({"type": "submit", "image": data_url()})
        draw.receive_json()  # no display: unlocked straight away
        draw.send_json({"type": "correction", "label": "ring"})
        draw.send_json({"type": "correction", "label": "cat"})  # not offered on the tablet: ignored
    # The suggestion sits beside the saved drawing; nothing is sorted yet.
    state = client.get("/api/label/next").json()
    assert state["visitor"] == "ring" and state["left"] == 1 and not sorted_dir.exists()
    # A person confirms it on /label; the drawing and its note move together.
    client.post("/api/label", json={"name": state["name"], "label": "ring"})
    assert len(list((sorted_dir / "ring").glob("*.png"))) == 1
    assert len(list((sorted_dir / "ring").glob("*.json"))) == 1
