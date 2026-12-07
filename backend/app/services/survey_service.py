
from fastapi import HTTPException

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models import (
    Substation,
    Feeder,
    SurveyWorkspace,
    SurveyRun,
)

from backend.app.schemas.survey import (
    SubstationCreate,
    SubstationUpdate,
    FeederCreate,
    FeederUpdate,
    SurveyRunCreate,
)


# ==========================================
# SUBSTATION MANAGEMENT
# ==========================================

def create_substation(
    db: Session,
    data: SubstationCreate,
):

    substation = Substation(
        name=data.name,
        code=data.code,
    )

    db.add(substation)

    try:
        db.commit()

    except IntegrityError:
        db.rollback()

        raise HTTPException(
            status_code=409,
            detail="Substation already exists.",
        )

    db.refresh(substation)

    return substation


def list_substations(db: Session):

    statement = select(Substation).order_by(
        Substation.name
    )

    return db.scalars(statement).all()


def get_substation(
    db: Session,
    substation_id: str,
):

    substation = db.get(
        Substation,
        substation_id,
    )

    if substation is None:

        raise HTTPException(
            status_code=404,
            detail="Substation not found.",
        )

    return substation


def update_substation(
    db: Session,
    substation_id: str,
    data: SubstationUpdate,
):

    substation = get_substation(db, substation_id)

    if data.name is not None:
        substation.name = data.name
    if data.code is not None:
        substation.code = data.code

    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Substation name already exists.",
        )

    db.refresh(substation)
    return substation


# ==========================================
# FEEDER MANAGEMENT
# ==========================================

def create_feeder(
    db: Session,
    substation_id: str,
    data: FeederCreate,
):

    # Verify parent substation exists
    get_substation(db, substation_id)

    feeder = Feeder(
        substation_id=substation_id,
        name=data.name,
        code=data.code,
    )

    # Automatically generate HT and LT
    feeder.workspaces = [
        SurveyWorkspace(network_type="HT"),
        SurveyWorkspace(network_type="LT"),
    ]

    db.add(feeder)

    try:
        db.commit()

    except IntegrityError:
        db.rollback()

        raise HTTPException(
            status_code=409,
            detail="Feeder already exists in this substation.",
        )

    db.refresh(feeder)

    return feeder


def list_feeders(
    db: Session,
    substation_id: str,
):

    get_substation(db, substation_id)

    statement = (
        select(Feeder)
        .where(
            Feeder.substation_id == substation_id
        )
        .options(
            selectinload(Feeder.workspaces)
        )
        .order_by(Feeder.name)
    )

    return db.scalars(statement).all()


def get_feeder(
    db: Session,
    feeder_id: str,
):

    statement = (
        select(Feeder)
        .where(Feeder.id == feeder_id)
        .options(selectinload(Feeder.workspaces))
    )
    feeder = db.scalars(statement).first()
    if feeder is None:
        raise HTTPException(
            status_code=404,
            detail="Feeder not found.",
        )
    return feeder


def update_feeder(
    db: Session,
    feeder_id: str,
    data: FeederUpdate,
):

    feeder = get_feeder(db, feeder_id)
    if data.name is not None:
        feeder.name = data.name
    if data.code is not None:
        feeder.code = data.code

    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Feeder already exists in this substation.",
        )

    db.refresh(feeder)
    return feeder


# ==========================================
# WORKSPACE MANAGEMENT
# ==========================================

def get_workspace(
    db: Session,
    workspace_id: str,
):

    workspace = db.get(
        SurveyWorkspace,
        workspace_id,
    )

    if workspace is None:

        raise HTTPException(
            status_code=404,
            detail="Survey workspace not found.",
        )

    return workspace


# ==========================================
# SURVEY RUN MANAGEMENT
# ==========================================

def create_survey_run(
    db: Session,
    workspace_id: str,
    data: SurveyRunCreate,
):

    get_workspace(db, workspace_id)

    eff_mode = data.image_processing_mode
    if data.input_type == "geotagged_images" and not eff_mode:
        eff_mode = "individual_pole_images"

    survey_run = SurveyRun(
        workspace_id=workspace_id,
        name=data.name,
        input_type=data.input_type,
        image_processing_mode=eff_mode,
        recursive_scan=bool(data.recursive_scan),
        status="created",
    )

    db.add(survey_run)
    db.commit()
    db.refresh(survey_run)

    return survey_run


def list_survey_runs(
    db: Session,
    workspace_id: str,
):

    get_workspace(db, workspace_id)

    statement = (
        select(SurveyRun)
        .where(
            SurveyRun.workspace_id == workspace_id
        )
        .order_by(
            SurveyRun.created_at.desc()
        )
    )

    return db.scalars(statement).all()
