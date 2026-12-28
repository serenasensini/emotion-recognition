from pydantic import BaseModel


class AnalyzeResponse(BaseModel):
    face: bool
    emotion: str | None = None
    confidence: float | None = None
    # Known person recognised in the frame, if any.
    person: str | None = None
    # Set only when the emotion is stable and the cooldown has elapsed: act only on non-null.
    command: str | None = None
    stable: bool = False


class CommandMap(BaseModel):
    commands: dict[str, str]
