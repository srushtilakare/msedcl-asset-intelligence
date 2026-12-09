
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ==========================================
# REQUEST SCHEMAS
# ==========================================

class NamedEntityCreate(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
    )

    name: str = Field(
        min_length=1,
        max_length=200,
    )

    code: str | None = Field(
        default=None,
        max_length=100,
    )


class SubstationCreate(NamedEntityCreate):
    pass


class SubstationUpdate(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str | None = Field(default=None, min_length=1, max_length=200)
    code: str | None = Field(default=None, max_length=100)


class FeederCreate(NamedEntityCreate):
    pass


class FeederUpdate(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str | None = Field(default=None, min_length=1, max_length=200)
    code: str | None = Field(default=None, max_length=100)


class SurveyRunCreate(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
    )

    name: str = Field(
        min_length=1,
        max_length=200,
    )

    input_type: Literal["video_srt", "geotagged_images"] = "video_srt"

    image_processing_mode: Literal["individual_pole_images", "original_scene_images", "multi_view_dji_images"] | None = None

    recursive_scan: bool = True


# ==========================================
# RESPONSE SCHEMAS
# ==========================================

class SubstationResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    code: str | None
    created_at: datetime


class WorkspaceResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: str
    feeder_id: str
    network_type: Literal["HT", "LT"]
    created_at: datetime


class FeederResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: str
    substation_id: str
    name: str
    code: str | None
    created_at: datetime

    workspaces: list[WorkspaceResponse] = Field(
        default_factory=list,
    )


class SurveyRunResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: str
    workspace_id: str
    name: str
    source_folder: str | None
    input_type: str = "video_srt"
    image_processing_mode: str | None = None
    recursive_scan: bool = True
    status: str
    created_at: datetime
