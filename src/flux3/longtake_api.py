"""Submission validation for generated job continuations."""
import json
from io import BytesIO
from typing import Literal

from fastapi import Request
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from flux3.constants import DEFAULT_LONGTAKE_OVERLAP
from flux3.errors import InvalidRequestError


class Continuation(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    prompt: str = Field(min_length=1, max_length=32768)
    video_frames: int = Field(default=73, ge=39, le=362)
    seed: int | None = Field(default=None, ge=0, le=2**63-1)
    overlap_frames: Literal[22, 39, 56] = DEFAULT_LONGTAKE_OVERLAP
    refiner: Literal['mmh3', 'synctile'] | None = None
    refiner_steps: int | None = Field(default=None, ge=1, le=12)
    include_parent_prompt: bool = True
    excluded_references: list[str] = Field(default_factory=list, max_length=128)

    @model_validator(mode='after')
    def valid_exclusions(self):
        import re
        if any(not re.fullmatch(r'[0-9a-f]{64}', value) for value in self.excluded_references):
            raise ValueError('excluded_references must contain SHA-256 hashes')
        return self
    preserve_parent_stills: bool = True
    ancestor_depth: Literal[1, 2, 'all'] | None = 'all'

    @model_validator(mode='before')
    @classmethod
    def integral_fields(cls, data):
        if isinstance(data,dict) and any(type(data.get(k)) in (bool,float) for k in ('ancestor_depth','overlap_frames')):
            raise ValueError('invalid reference depth or overlap')
        return data

    @model_validator(mode='after')
    def aligned(self):
        if not self.prompt.strip() or (self.video_frames-5)%17 or self.video_frames<=self.overlap_frames:
            raise ValueError('nonblank prompt and an H3-aligned child longer than the overlap are required')
        return self


async def parse_extension(request: Request):
    stills=[]
    try:
        if request.headers.get('content-type','').startswith('multipart/form-data'):
            async with request.form(max_files=9,max_fields=12) as form:
                data={}; total=0
                for key,value in form.multi_items():
                    if key=='ref_image' and hasattr(value,'read'):
                        raw=await value.read(8_000_001); total+=len(raw)
                        if len(raw)>8_000_000 or total>24_000_000: raise ValueError('reference uploads too large')
                        with Image.open(BytesIO(raw)) as im:
                            if im.width*im.height>16_777_216: raise ValueError('reference dimensions too large')
                            im.verify()
                        stills.append(raw)
                    else:
                        if not isinstance(value,str) or key in data: raise ValueError('invalid or duplicate form field')
                        if key == 'excluded_references': value=json.loads(value)
                        elif key in ('video_frames','overlap_frames','seed','refiner_steps'): value=int(value)
                        elif key=='ancestor_depth' and value!='all': value=None if value=='null' else int(value)
                        elif key in ('preserve_parent_stills', 'include_parent_prompt'):
                            if value not in ('true','false'): raise ValueError('expected true or false')
                            value=value=='true'
                        data[key]=value
        else:
            data=await request.json()
        return Continuation.model_validate(data),stills
    except (ValueError,ValidationError,OSError,Image.DecompressionBombError) as exc:
        raise InvalidRequestError(str(exc)[:500]) from exc
