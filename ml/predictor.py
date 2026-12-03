"""Responsável pelo carregamento em memória e execução de inferências LFP."""

from pathlib import Path
from typing import Dict, Any
import joblib
import pandas as pd
from ml.loader import Carregador


class Modelo:
    """Encapsula o pipeline Scikit-Learn serializado (.pkl) sob padrão Singleton."""

    _instancia_modelo = None
    _caminho_carregado: Path | None = None

    @classmethod
    def carregar_modelo(cls, caminho_modelo: str | Path):
        """Carrega o pipeline uma única vez em memória para baixa latência."""
        caminho = Path(caminho_modelo)
        if not caminho.exists():
            raise FileNotFoundError(
                f"Artefato do modelo não encontrado em '{caminho}'. "
                "Exporte 'lfp_soh_model.pkl' pelo notebook e copie para artifacts/."
            )

        if cls._instancia_modelo is None or cls._caminho_carregado != caminho:
            cls._instancia_modelo = joblib.load(caminho)
            cls._caminho_carregado = caminho

        return cls._instancia_modelo

    @classmethod
    def predizer(
        cls, dados_entrada: Dict[str, float], caminho_modelo: str | Path
    ) -> Dict[str, Any]:
        """Executa a classificação do estado de saúde/risco da bateria LFP."""
        pipeline = cls.carregar_modelo(caminho_modelo)

        # Converte para matriz numérica na ordem exata das features do Pipeline
        df_entrada = pd.DataFrame([dados_entrada])[Carregador.FEATURE_COLUMNS]
        X_entrada = df_entrada.values.astype(float)

        codigo_predito = int(pipeline.predict(X_entrada)[0])
        rotulo = "degraded" if codigo_predito == 1 else "healthy"

        if hasattr(pipeline, "predict_proba"):
            probabilidades = pipeline.predict_proba(X_entrada)[0]
            prob_degraded = float(probabilidades[1])
        else:
            prob_degraded = 1.0 if codigo_predito == 1 else 0.0

        return {
            "prediction_code": codigo_predito,
            "prediction_label": rotulo,
            "probability_degraded": round(prob_degraded, 4),
        }
