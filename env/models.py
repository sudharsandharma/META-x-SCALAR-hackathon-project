"""Pydantic models for observations, actions, and rewards."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Observation(BaseModel):
    """What the agent sees after reset or step."""

    files: dict[str, str] = Field(default_factory=dict)
    issue_description: str = ""
    test_results: dict[str, bool] = Field(default_factory=dict)
    step_count: int = Field(ge=0, default=0)

    model_config = {"frozen": False}


class Action(BaseModel):
    """Agent action: edit a file, run tests, or submit."""

    action_type: Literal["edit", "run_tests", "submit"]
    file_name: Optional[str] = None
    new_code: Optional[str] = None

    @field_validator("file_name")
    @classmethod
    def file_name_for_edit(cls, v: Optional[str], info):
        if info.data.get("action_type") == "edit" and (v is None or not str(v).strip()):
            raise ValueError("file_name is required for edit actions")
        return v

    @field_validator("new_code")
    @classmethod
    def new_code_for_edit(cls, v: Optional[str], info):
        if info.data.get("action_type") == "edit" and v is None:
            raise ValueError("new_code is required for edit actions")
        return v


class Reward(BaseModel):
    """Scalar reward with optional diagnostic breakdown (all floats in [0, 1] for value)."""

    value: float = Field(ge=0.0, le=1.0)
    components: dict[str, float] = Field(default_factory=dict)

    model_config = {"frozen": True}
