
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.database.session import get_db

from backend.app.schemas.survey import (
    SubstationCreate,
    SubstationUpdate,
    SubstationResponse,
    FeederCreate,
    FeederUpdate,
    FeederResponse,
    WorkspaceResponse,
    SurveyRunCreate,
    SurveyRunResponse,
)

from backend.app.services import survey_service


router = APIRouter(
    tags=["Survey Management"]
)

DBSession = Annotated[
    Session,
    Depends(get_db),
]


# ==========================================
# SUBSTATION ENDPOINTS
# ==========================================

@router.post(
    "/substations",
    response_model=SubstationResponse,
    status_code=201,
)
def create_substation(
    data: SubstationCreate,
    db: DBSession,
):

    return survey_service.create_substation(
        db,
        data,
    )


@router.get(
    "/substations",
    response_model=list[SubstationResponse],
)
def list_substations(db: DBSession):

    return survey_service.list_substations(db)


@router.get(
    "/substations/{substation_id}",
    response_model=SubstationResponse,
)
def get_substation(
    substation_id: str,
    db: DBSession,
):

    return survey_service.get_substation(
        db,
        substation_id,
    )


@router.patch(
    "/substations/{substation_id}",
    response_model=SubstationResponse,
)
def update_substation(
    substation_id: str,
    data: SubstationUpdate,
    db: DBSession,
):

    return survey_service.update_substation(
        db,
        substation_id,
        data,
    )


# ==========================================
# FEEDER ENDPOINTS
# ==========================================

@router.post(
    "/substations/{substation_id}/feeders",
    response_model=FeederResponse,
    status_code=201,
)
def create_feeder(
    substation_id: str,
    data: FeederCreate,
    db: DBSession,
):

    return survey_service.create_feeder(
        db,
        substation_id,
        data,
    )


@router.get(
    "/substations/{substation_id}/feeders",
    response_model=list[FeederResponse],
)
def list_feeders(
    substation_id: str,
    db: DBSession,
):

    return survey_service.list_feeders(
        db,
        substation_id,
    )


@router.get(
    "/feeders/{feeder_id}",
    response_model=FeederResponse,
)
def get_feeder(
    feeder_id: str,
    db: DBSession,
):

    return survey_service.get_feeder(
        db,
        feeder_id,
    )


@router.patch(
    "/feeders/{feeder_id}",
    response_model=FeederResponse,
)
def update_feeder(
    feeder_id: str,
    data: FeederUpdate,
    db: DBSession,
):

    return survey_service.update_feeder(
        db,
        feeder_id,
        data,
    )


# ==========================================
# WORKSPACE ENDPOINTS
# ==========================================

@router.get(
    "/workspaces/{workspace_id}",
    response_model=WorkspaceResponse,
)
def get_workspace(
    workspace_id: str,
    db: DBSession,
):

    return survey_service.get_workspace(
        db,
        workspace_id,
    )


# ==========================================
# SURVEY ENDPOINTS
# ==========================================

@router.post(
    "/workspaces/{workspace_id}/surveys",
    response_model=SurveyRunResponse,
    status_code=201,
)
def create_survey_run(
    workspace_id: str,
    data: SurveyRunCreate,
    db: DBSession,
):

    return survey_service.create_survey_run(
        db,
        workspace_id,
        data,
    )


@router.get(
    "/workspaces/{workspace_id}/surveys",
    response_model=list[SurveyRunResponse],
)
def list_survey_runs(
    workspace_id: str,
    db: DBSession,
):

    return survey_service.list_survey_runs(
        db,
        workspace_id,
    )
