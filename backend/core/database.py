from datetime import datetime, timezone

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    DateTime,
    JSON
)

from sqlalchemy.orm import declarative_base, sessionmaker

from core.config import settings


# =========================================
# DATABASE CONNECTION
# =========================================

connect_args = {}

if settings.DATABASE_URL.startswith("sqlite"):
    connect_args = {
        "check_same_thread": False
    }

else:
    connect_args = {
        "connect_timeout": 10
    }

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,

    # Check connections before using them
    pool_pre_ping=True,

    # Recycle connections every 5 minutes
    pool_recycle=300,

    # Avoid waiting indefinitely for connections
    pool_timeout=30
)


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


# =========================================
# PROJECT DATABASE MODEL
# =========================================

class ProjectRecord(Base):

    __tablename__ = "projects"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    job_id = Column(
        String(100),
        unique=True,
        nullable=False,
        index=True
    )

    prompt = Column(
        Text,
        nullable=False
    )

    status = Column(
        String(30),
        default="queued",
        nullable=False
    )

    progress = Column(
        Integer,
        default=0
    )

    current_step = Column(
        String(255),
        default="Waiting"
    )

    results = Column(
        JSON,
        nullable=True
    )

    error = Column(
        Text,
        nullable=True
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc)
    )

    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc)
    )


# =========================================
# DATABASE SESSION
# =========================================

def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()


# =========================================
# INITIALIZE DATABASE
# =========================================

def initialize_database():

    Base.metadata.create_all(bind=engine)