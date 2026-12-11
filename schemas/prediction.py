"""Contratos de dados com validação estrita dos limites físicos de baterias LFP."""

from typing import List
from pydantic import BaseModel, Field


class PredictionPathSchema(BaseModel):
    """Parâmetro de rota para identificação única de um diagnóstico LFP."""

    prediction_id: int = Field(
        ..., ge=1, description="ID numérico do diagnóstico LFP"
    )


class LfpBatteryInputSchema(BaseModel):
    """Indicadores operacionais extraídos do BMS do banco de baterias LFP."""

    cycle_count: int = Field(
        ..., ge=0, le=5000,
        description="Ciclos acumulados de carga/descarga (0 a 5000)",
        examples=[250],
    )
    battery_temp_c: float = Field(
        ..., ge=-30.0, le=90.0,
        description="Temperatura média operacional (-30.0 a 90.0 °C)",
        examples=[24.0],
    )
    internal_resistance_mohm: float = Field(
        ..., ge=1.0, le=250.0,
        description="Resistência interna medida (1.0 a 250.0 mOhm)",
        examples=[12.5],
    )
    fast_charge_pct: float = Field(
        ..., ge=0.0, le=100.0,
        description="Percentual de recargas rápidas em CC (0.0 a 100.0 %)",
        examples=[10.0],
    )
    avg_c_rate: float = Field(
        ..., ge=0.01, le=5.0,
        description="Taxa média de corrente em C-rate (0.01 a 5.0 C)",
        examples=[0.75],
    )
    depth_of_discharge_pct: float = Field(
        ..., ge=5.0, le=100.0,
        description="Profundidade média de descarga DoD (5.0 a 100.0 %)",
        examples=[45.0],
    )


class DiagnosisResponseSchema(BaseModel):
    """Resposta detalhada do diagnóstico de saúde da bateria LFP."""

    id: int
    cycle_count: int
    battery_temp_c: float
    internal_resistance_mohm: float
    fast_charge_pct: float
    avg_c_rate: float
    depth_of_discharge_pct: float
    prediction_label: str = Field(..., description="'healthy' ou 'degraded'")
    probability_degraded: float = Field(
        ..., description="Probabilidade estimada de degradação (0 a 1)"
    )
    created_at: str


class DiagnosisListSchema(BaseModel):
    """Lista de diagnósticos históricos persistidos."""

    predictions: List[DiagnosisResponseSchema]


class MessageSchema(BaseModel):
    """Mensagem genérica de confirmação ou erro."""

    message: str
