"""Definição do modelo de banco de dados SQLite e gerenciamento de sessão."""

import os
from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "db.sqlite3"
DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class LfpBatteryDiagnosis(Base):
    """Registro histórico de diagnósticos de saúde de baterias LFP."""

    __tablename__ = "lfp_battery_diagnoses"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)

    cycle_count = Column(Integer, nullable=False)
    battery_temp_c = Column(Float, nullable=False)
    internal_resistance_mohm = Column(Float, nullable=False)
    fast_charge_pct = Column(Float, nullable=False)
    avg_c_rate = Column(Float, nullable=False)
    depth_of_discharge_pct = Column(Float, nullable=False)

    prediction_label = Column(String(20), nullable=False)
    probability_degraded = Column(Float, nullable=False)
    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    def to_dict(self) -> dict:
        """Serializa a entidade para dicionário compatível com JSON."""
        return {
            "id": self.id,
            "cycle_count": self.cycle_count,
            "battery_temp_c": self.battery_temp_c,
            "internal_resistance_mohm": self.internal_resistance_mohm,
            "fast_charge_pct": self.fast_charge_pct,
            "avg_c_rate": self.avg_c_rate,
            "depth_of_discharge_pct": self.depth_of_discharge_pct,
            "prediction_label": self.prediction_label,
            "probability_degraded": self.probability_degraded,
            "created_at": self.created_at.isoformat(),
        }


def init_db() -> None:
    """Cria as tabelas no banco de dados caso ainda não existam."""
    Base.metadata.create_all(bind=engine)
