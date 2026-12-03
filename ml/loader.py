"""Responsável pelo carregamento de datasets LFP e Golden Datasets."""

from pathlib import Path
from typing import Tuple
import pandas as pd


class Carregador:
    """Carrega dados tabulares de baterias LFP e separa entrada (X) e alvo (y)."""

    FEATURE_COLUMNS = [
        "cycle_count",
        "battery_temp_c",
        "internal_resistance_mohm",
        "fast_charge_pct",
        "avg_c_rate",
        "depth_of_discharge_pct",
    ]

    @classmethod
    def carregar_dataset(
        cls, caminho_arquivo: str | Path, coluna_alvo: str = "health_status"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Lê um arquivo CSV e retorna (X, y) validados."""
        caminho = Path(caminho_arquivo)
        if not caminho.exists():
            raise FileNotFoundError(f"Arquivo de dados não encontrado: {caminho}")

        df = pd.read_csv(caminho)

        colunas_faltantes = set(cls.FEATURE_COLUMNS + [coluna_alvo]) - set(df.columns)
        if colunas_faltantes:
            raise ValueError(f"Colunas ausentes no dataset: {colunas_faltantes}")

        X = df[cls.FEATURE_COLUMNS].copy()
        y_raw = df[coluna_alvo]

        if y_raw.dtype == object:
            y = y_raw.map({"healthy": 0, "degraded": 1})
        else:
            y = y_raw.astype(int)

        return X, y
