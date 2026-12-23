"""API tests against a real Postgres (the models use JSONB and UUID).

Set TEST_DATABASE_URL to a throwaway database to run them, e.g.
    docker run -d --rm -p 54329:5432 -e POSTGRES_PASSWORD=test -e POSTGRES_DB=test postgres:16
    TEST_DATABASE_URL=postgresql://postgres:test@localhost:54329/test pytest

They are skipped without it, so they can never touch the live registry.
"""
import io
import os
from pathlib import Path

import pytest

TEST_DB = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL not set")

if TEST_DB:
    # The module drops every table, so refuse anything not obviously a test DB.
    assert "test" in TEST_DB.rsplit("/", 1)[-1], "TEST_DATABASE_URL must name a test database"
    # Set before main is imported: database.py reads it at import time and
    # load_dotenv never overrides an existing variable.
    os.environ["DATABASE_URL"] = TEST_DB

from tests.test_matching import textured  # noqa: E402


def png(img):
    import cv2

    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def jpeg(img, quality=70):
    import cv2

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi import Request
    from fastapi.testclient import TestClient

    import auth
    import main
    import storage
    from database import Base, engine

    storage.LOCAL_DIR = tmp_path_factory.mktemp("uploads")
    main._anchor_asset = lambda *a, **k: None  # no blockchain in tests

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    raw = engine.raw_connection()
    try:
        raw.cursor().execute((Path(main.__file__).parent / "schema.sql").read_text())
        raw.commit()
    finally:
        raw.close()

    # "X-Test-User: alice" stands in for a verified token.
    def fake_user(request: Request):
        name = request.headers.get("X-Test-User")
        return {"sub": name, "email": f"{name}@example.com"} if name else None

    main.app.dependency_overrides[auth.optional_user] = fake_user
    with TestClient(main.app) as c:
        yield c
    main.app.dependency_overrides.clear()


def register(client, data, user="alice", name="orig.png"):
    return client.post(
        "/upload-asset/",
        files={"file": (name, io.BytesIO(data), "image/png")},
        headers={"X-Test-User": user},
    )


def check(client, data, user=None, name="evidence.png"):
    headers = {"X-Test-User": user} if user else {}
    response = client.post(
        "/upload", files={"file": (name, io.BytesIO(data), "image/png")}, headers=headers
    )
    assert response.status_code == 200, response.text
    return response.json()["files"][0]


def test_health(client):
    assert client.get("/health").status_code == 200


def test_me_anonymous_and_signed_in(client):
    assert client.get("/me").json()["authenticated"] is False
    body = client.get("/me", headers={"X-Test-User": "alice"}).json()
    assert body["authenticated"] and body["actor"] == "user:alice"


def test_registering_requires_an_account(client):
    response = client.post("/upload-asset/", files={"file": ("a.png", b"x", "image/png")})
    assert response.status_code == 401


def test_registering_rejects_empty_and_non_image_files(client):
    assert register(client, b"").status_code == 400
    assert register(client, b"not an image").status_code >= 400


def test_register_then_verify_ladder(client):
    original = textured(101)
    data = png(original)

    created = register(client, data)
    assert created.status_code == 201, created.text
    asset_id = created.json()["id"]

    # Re-registering the same bytes is idempotent for the owner...
    again = register(client, data)
    assert again.status_code == 200 and again.json()["duplicate"] and again.json()["id"] == asset_id
    # ...and refused, without revealing the owner, for anyone else.
    other = register(client, data, user="bob")
    assert other.status_code == 409 and other.json()["duplicate"]

    # The identical file verifies as authentic.
    assert check(client, data)["verification_status"] == "VERIFIED_AUTHENTIC"
    # The same picture re-encoded is a re-saved copy, not a forgery.
    assert check(client, jpeg(original))["verification_status"] == "RESAVED_COPY"
    # A crop with nothing changed inside it is called out as possibly cropped.
    h, w = original.shape[:2]
    assert check(client, jpeg(original[:, : int(w * 0.6)]))["verification_status"] == "CROPPED_COPY"
    # An edited copy is flagged.
    import cv2

    edited = original.copy()
    cv2.rectangle(edited, (100, 100), (260, 260), (0, 255, 0), -1)
    assert check(client, jpeg(edited))["verification_status"] == "TAMPERED_MANIPULATED"
    # An unrelated picture matches nothing.
    assert check(client, png(textured(202)))["verification_status"] == "UNREGISTERED_ASSET"


def test_assets_are_listed_only_for_their_owner(client):
    register(client, png(textured(303)), user="carol")
    assert client.get("/assets").status_code == 401
    carol = client.get("/assets", headers={"X-Test-User": "carol"}).json()
    dave = client.get("/assets", headers={"X-Test-User": "dave"}).json()
    assert carol["total"] >= 1 and dave["total"] == 0


def test_original_image_is_private_to_its_owner(client):
    asset_id = register(client, png(textured(404)), user="erin").json()["id"]
    assert client.get(f"/view-asset/{asset_id}", headers={"X-Test-User": "erin"}).status_code == 200
    assert client.get(f"/view-asset/{asset_id}", headers={"X-Test-User": "mallory"}).status_code == 404
    assert client.get(f"/view-asset/{asset_id}").status_code == 404


def test_custody_chain_of_a_registration_is_intact(client):
    asset_id = register(client, png(textured(505)), user="frank").json()["id"]
    report = client.get(f"/custody/asset/{asset_id}/verify", headers={"X-Test-User": "frank"}).json()
    assert report["intact"] and report["entries"] >= 1
