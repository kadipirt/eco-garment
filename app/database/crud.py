# app/database/crud.py
from sqlalchemy.orm import Session  # pyright: ignore[reportMissingImports]
from . import models, schemas
from typing import List, Optional

# Users
def get_user_by_email(db: Session, email: str) -> Optional[models.User]:
    return db.query(models.User).filter(models.User.email == email).first()

def create_user(db: Session, user_in: schemas.UserCreate) -> models.User:
    db_user = models.User(email=user_in.email, name=user_in.name)
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user

# Predictions
def create_prediction(db: Session, pred_in: schemas.PredictionCreate) -> models.Prediction:
    db_pred = models.Prediction(
        filename=pred_in.filename,
        predicted_label=pred_in.predicted_label,
        confidence=str(pred_in.confidence),
        user_id=pred_in.user_id
    )
    db.add(db_pred)
    db.commit()
    db.refresh(db_pred)
    return db_pred

def list_predictions(db: Session, skip: int = 0, limit: int = 100) -> List[models.Prediction]:
    return db.query(models.Prediction).order_by(models.Prediction.created_at.desc()).offset(skip).limit(limit).all()