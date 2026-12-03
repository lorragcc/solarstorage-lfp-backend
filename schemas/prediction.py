"""Contratos de dados com validação estrita dos limites físicos de baterias LFP."""

from typing import List
from pydantic import BaseModel, Field


class LfpBatteryInputSchema(BaseModel):
    """Indicadores operacionais extraídos do BMS do banco de baterias LFP."""

    cycle_count: int = Field(
        ..., ge=0, le=5000,
        description="Total acumulado de ciclos de carga/descarga (0 a 5000)",
        examples=[650],
    )
    battery_temp_c: float = Field(
        ..., ge=-20.0, le=65.0,
        description="Temperatura média operacional das células (-20.0 a 65.0 °C)",
        examples=[27.5],
    )
    internal_resistance_mohm: float = Field(
        ..., ge=1.0, le=250.0,
        description="Resistência interna medida pelo BMS (1.0 a 250.0 mOhm)",
        examples=[18.5],
    )
    fast_charge_pct: float = Field(
        ..., ge=0.0, le=100.0,
        description="Percentual de recargas rápidas em corrente contínua (0.0 a 100.0%)",
        examples=[22.0],
    )
    avg_c_rate: float = Field(
        ..., ge=0.05, le=5.0,
        description="Taxa média de corrente em C-rate (0.05 a 5.0 C)",
        examples=[1.10],
    )
    depth_of_discharge_pct: float = Field(
        ..., ge=5.0, le=100.0,
        description="Profundidade média de descarga por ciclo (5.0 a 100.0%)",
        examples=[60.0],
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
