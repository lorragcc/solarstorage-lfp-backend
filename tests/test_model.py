"""Auditoria automatizada de desempenho do modelo LFP (Quality Gate)."""

from pathlib import Path
from ml.loader import Carregador
from ml.predictor import Modelo
from ml.evaluator import Avaliador

BACKEND_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BACKEND_DIR / "artifacts" / "lfp_soh_model.pkl"
GOLDEN_PATH = BACKEND_DIR / "artifacts" / "golden_dataset.csv"

# Thresholds calibrados com base na avaliação holdout do notebook (Acc = 0.9964, Recall = 0.7407)
MIN_ACCURACY = 0.95
MIN_RECALL_DEGRADED = 0.70


def test_artefatos_existem():
    """Garante que o pipeline treinado e o Golden Dataset estão presentes antes do release."""
    assert MODEL_PATH.exists(), f"Modelo não encontrado em {MODEL_PATH}"
    assert GOLDEN_PATH.exists(), f"Golden dataset não encontrado em {GOLDEN_PATH}"


def test_desempenho_minimo_modelo():
    """Verifica se o pipeline .pkl atende aos thresholds de acurácia e recall."""
    X_golden, y_golden = Carregador.carregar_dataset(GOLDEN_PATH)
    pipeline = Modelo.carregar_modelo(MODEL_PATH)
    metricas = Avaliador.avaliar_modelo(pipeline, X_golden, y_golden)

    assert metricas["accuracy"] >= MIN_ACCURACY, (
        f"Acurácia ({metricas['accuracy']}) abaixo do threshold ({MIN_ACCURACY})"
    )
    assert metricas["recall"] >= MIN_RECALL_DEGRADED, (
        f"Recall ({metricas['recall']}) abaixo do threshold ({MIN_RECALL_DEGRADED})"
    )
