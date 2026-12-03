"""Responsável pela auditoria automatizada das métricas do modelo LFP."""

from typing import Dict
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class Avaliador:
    """Calcula métricas padrão de classificação binária sobre conjuntos de validação."""

    @staticmethod
    def avaliar_modelo(modelo, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Retorna acurácia, precisão, recall e F1-score para a classe positiva (degraded)."""
        y_pred = modelo.predict(X_test)

        return {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        }
