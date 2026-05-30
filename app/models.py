# PROMPT: Create database (SQLAlchemy) and Pydantic v2 schemas (models.py) for the Retail Store Intelligence platform. It must exactly match the challenge's JSON event structure, support database indices for fast analytic queries, and provide helpers to serialize/deserialize between Pydantic and SQLAlchemy models.
# CHANGES MADE: Implemented SQLAlchemy EventModel with indexes on store_id, visitor_id, timestamp, and event_type. Created Pydantic v2 RetailEvent and EventMetadata schemas, including validators and mapping methods for clean conversion to database entities.

import json
from datetime import datetime
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import Column, String, Integer, Float, Boolean, DateTime, Index
from app.database import Base

# SQLAlchemy Models
class EventModel(Base):
    __tablename__ = "events"

    event_id = Column(String, primary_key=True, index=True)
    store_id = Column(String, index=True, nullable=False)
    camera_id = Column(String, nullable=False)
    visitor_id = Column(String, index=True, nullable=False)
    event_type = Column(String, index=True, nullable=False)
    timestamp = Column(String, index=True, nullable=False)  # ISO-8601 string
    zone_id = Column(String, nullable=True)
    dwell_ms = Column(Integer, default=0)
    is_staff = Column(Boolean, index=True, default=False)
    confidence = Column(Float, nullable=False)

    # Metadata fields flattened for database optimization
    queue_depth = Column(Integer, nullable=True)
    sku_zone = Column(String, nullable=True)
    session_seq = Column(Integer, default=1)

    # Composite indices for analytic query performance
    __table_args__ = (
        Index("idx_store_time_staff", "store_id", "timestamp", "is_staff"),
        Index("idx_visitor_session", "visitor_id", "session_seq"),
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "store_id": self.store_id,
            "camera_id": self.camera_id,
            "visitor_id": self.visitor_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "zone_id": self.zone_id,
            "dwell_ms": self.dwell_ms,
            "is_staff": self.is_staff,
            "confidence": self.confidence,
            "metadata": {
                "queue_depth": self.queue_depth,
                "sku_zone": self.sku_zone,
                "session_seq": self.session_seq
            }
        }

# Pydantic v2 Validation Schemas
class EventMetadata(BaseModel):
    queue_depth: Optional[int] = Field(default=None)
    sku_zone: Optional[str] = Field(default=None)
    session_seq: int = Field(default=1, ge=1)

class RetailEvent(BaseModel):
    event_id: str
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: str
    timestamp: str
    zone_id: Optional[str] = Field(default=None)
    dwell_ms: int = Field(default=0, ge=0)
    is_staff: bool = Field(default=False)
    confidence: float = Field(ge=0.0, le=1.0)
    metadata: EventMetadata

    @field_validator("event_type")
    @classmethod
    def validate_event_type(cls, v: str) -> str:
        valid_types = {
            "ENTRY", "EXIT", "ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL",
            "BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON", "REENTRY"
        }
        if v not in valid_types:
            raise ValueError(f"Invalid event_type: {v}. Must be one of {valid_types}")
        return v

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: str) -> str:
        try:
            # Enforce ISO-8601 formatting checks
            if v.endswith("Z"):
                datetime.fromisoformat(v.replace("Z", "+00:00"))
            else:
                datetime.fromisoformat(v)
        except Exception:
            raise ValueError("timestamp must be a valid ISO-8601 formatted string")
        return v

    def to_sqlalchemy(self) -> EventModel:
        return EventModel(
            event_id=self.event_id,
            store_id=self.store_id,
            camera_id=self.camera_id,
            visitor_id=self.visitor_id,
            event_type=self.event_type,
            timestamp=self.timestamp,
            zone_id=self.zone_id,
            dwell_ms=self.dwell_ms,
            is_staff=self.is_staff,
            confidence=self.confidence,
            queue_depth=self.metadata.queue_depth,
            sku_zone=self.metadata.sku_zone,
            session_seq=self.metadata.session_seq
        )
