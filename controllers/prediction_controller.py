"""Endpoints REST para diagnóstico de saúde de baterias LFP e histórico."""

import os
from pathlib import Path
from flask_openapi3 import APIBlueprint, Tag
from ml.predictor import Modelo
from model.prediction import SessionLocal, LfpBatteryDiagnosis
from schemas.prediction import (
    LfpBatteryInputSchema,
    DiagnosisResponseSchema,
    DiagnosisListSchema,
    MessageSchema,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "artifacts" / "lfp_soh_model.pkl"

pred_tag = Tag(
    name="Diagnóstico LFP (SoH)",
    description="Classificação de saúde operacional de baterias LiFePO4 e histórico",
)

prediction_bp = APIBlueprint(
    "predictions",
    __name__,
    url_prefix="/api/v1",
    abp_tags=[pred_tag],
)


def _obter_caminho_modelo() -> Path:
    return Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


@prediction_bp.post(
    "/predict",
    summary="Diagnosticar estado de saúde (SoH) de banco de baterias LFP",
    responses={200: DiagnosisResponseSchema, 500: MessageSchema},
)
def criar_predicao(body: LfpBatteryInputSchema):
    """Recebe os 6 indicadores do BMS, executa o pipeline LFP e persiste no SQLite."""
    dados = body.model_dump()

    try:
        resultado = Modelo.predizer(dados, _obter_caminho_modelo())
    except FileNotFoundError as exc:
        return {"message": str(exc)}, 500

    sessao = SessionLocal()
    try:
        novo_registro = LfpBatteryDiagnosis(
            **dados,
            prediction_label=resultado["prediction_label"],
            probability_degraded=resultado["probability_degraded"],
        )
        sessao.add(novo_registro)
        sessao.commit()
        sessao.refresh(novo_registro)
        return novo_registro.to_dict(), 200
    except Exception as exc:
        sessao.rollback()
        return {"message": f"Erro ao persistir diagnóstico: {exc}"}, 500
    finally:
        sessao.close()


@prediction_bp.get(
    "/predictions",
    summary="Listar histórico de diagnósticos LFP",
    responses={200: DiagnosisListSchema},
)
def listar_predicoes():
    """Retorna os 20 diagnósticos mais recentes ordenados por ID decrescente."""
    sessao = SessionLocal()
    try:
        registros = (
            sessao.query(LfpBatteryDiagnosis)
            .order_by(LfpBatteryDiagnosis.id.desc())
            .limit(20)
            .all()
        )
        return {"predictions": [reg.to_dict() for reg in registros]}, 200
    finally:
        sessao.close()


@prediction_bp.delete(
    "/predictions",
    summary="Limpar histórico de diagnósticos LFP",
    responses={200: MessageSchema},
)
def limpar_predicoes():
    """Remove todos os registros históricos do banco de dados."""
    sessao = SessionLocal()
    try:
        sessao.query(LfpBatteryDiagnosis).delete()
        sessao.commit()
        return {"message": "Histórico de diagnósticos removido com sucesso."}, 200
    finally:
        sessao.close()
