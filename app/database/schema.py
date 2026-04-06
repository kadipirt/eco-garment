# app/database/schemas.py
from pydantic import BaseModel, EmailStr  # pyright: ignore[reportMissingImports]
from typing import Optional
from datetime import datetime

class UserCreate(BaseModel):
    email: EmailStr
    name: Optional[str]

class UserRead(BaseModel):
    id: int
    email: EmailStr
    name: Optional[str]
    is_active: bool
    created_at: datetime
    class Config:
        orm_mode = True

class PredictionCreate(BaseModel):
    filename: Optional[str]
    predicted_label: str
    confidence: float
    user_id: Optional[int]

class PredictionRead(BaseModel):
    id: int
    filename: Optional[str]
    predicted_label: str
    confidence: float
    created_at: datetime
    user_id: Optional[int]
    class Config:
        orm_mode = True