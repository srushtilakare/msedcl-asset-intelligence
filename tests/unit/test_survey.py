
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.main import app
from backend.app.database.session import Base, get_db
from backend.app.database import models


@pytest.fixture
def client(tmp_path):

    database_path = tmp_path / "test.db"

    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):
        connection.execute("PRAGMA foreign_keys=ON")

    TestingSession = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()

        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def create_substation(client, name="Test Substation"):

    response = client.post(
        "/api/v1/substations",
        json={"name": name, "code": "SUB001"},
    )

    assert response.status_code == 201

    return response.json()


def create_feeder(client, substation_id, name="Test Feeder"):

    response = client.post(
        f"/api/v1/substations/{substation_id}/feeders",
        json={"name": name, "code": "F001"},
    )

    assert response.status_code == 201

    return response.json()


def test_create_substation(client):

    data = create_substation(client)

    assert data["name"] == "Test Substation"
    assert data["id"]


def test_list_substations(client):

    create_substation(client)

    response = client.get("/api/v1/substations")

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_duplicate_substation(client):

    create_substation(client)

    response = client.post(
        "/api/v1/substations",
        json={"name": "Test Substation"},
    )

    assert response.status_code == 409


def test_empty_substation_name(client):

    response = client.post(
        "/api/v1/substations",
        json={"name": "   "},
    )

    assert response.status_code == 422


def test_create_feeder(client):

    substation = create_substation(client)

    feeder = create_feeder(
        client,
        substation["id"],
    )

    assert feeder["name"] == "Test Feeder"
    assert feeder["substation_id"] == substation["id"]


def test_automatic_ht_lt_workspaces(client):

    substation = create_substation(client)

    feeder = create_feeder(
        client,
        substation["id"],
    )

    workspaces = feeder["workspaces"]

    assert len(workspaces) == 2

    network_types = {
        workspace["network_type"]
        for workspace in workspaces
    }

    assert network_types == {"HT", "LT"}


def test_duplicate_feeder(client):

    substation = create_substation(client)

    create_feeder(client, substation["id"])

    response = client.post(
        f"/api/v1/substations/{substation['id']}/feeders",
        json={"name": "Test Feeder"},
    )

    assert response.status_code == 409


def test_invalid_substation(client):

    response = client.post(
        "/api/v1/substations/invalid-id/feeders",
        json={"name": "Test Feeder"},
    )

    assert response.status_code == 404


def test_create_survey(client):

    substation = create_substation(client)

    feeder = create_feeder(
        client,
        substation["id"],
    )

    ht_workspace = next(
        workspace
        for workspace in feeder["workspaces"]
        if workspace["network_type"] == "HT"
    )

    response = client.post(
        f"/api/v1/workspaces/{ht_workspace['id']}/surveys",
        json={"name": "HT Survey 01"},
    )

    assert response.status_code == 201
    assert response.json()["status"] == "created"


def test_ht_lt_survey_isolation(client):

    substation = create_substation(client)

    feeder = create_feeder(
        client,
        substation["id"],
    )

    workspaces = {
        workspace["network_type"]: workspace["id"]
        for workspace in feeder["workspaces"]
    }

    response = client.post(
        f"/api/v1/workspaces/{workspaces['HT']}/surveys",
        json={"name": "HT Survey 01"},
    )

    assert response.status_code == 201

    ht_surveys = client.get(
        f"/api/v1/workspaces/{workspaces['HT']}/surveys"
    )

    lt_surveys = client.get(
        f"/api/v1/workspaces/{workspaces['LT']}/surveys"
    )

    assert len(ht_surveys.json()) == 1
    assert len(lt_surveys.json()) == 0


def test_multiple_survey_runs(client):

    substation = create_substation(client)

    feeder = create_feeder(
        client,
        substation["id"],
    )

    workspace_id = feeder["workspaces"][0]["id"]

    for name in ["Survey 01", "Survey 02"]:

        response = client.post(
            f"/api/v1/workspaces/{workspace_id}/surveys",
            json={"name": name},
        )

        assert response.status_code == 201

    response = client.get(
        f"/api/v1/workspaces/{workspace_id}/surveys"
    )

    assert len(response.json()) == 2
