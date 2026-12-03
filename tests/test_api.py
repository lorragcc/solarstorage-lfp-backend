"""Testes funcionais caixa-preta (Classes de Equivalência e Valor Limite) na API LFP."""

import copy

PAYLOAD_VALIDO_BASE = {
    "cycle_count": 650,
    "battery_temp_c": 27.5,
    "internal_resistance_mohm": 18.5,
    "fast_charge_pct": 22.0,
    "avg_c_rate": 1.10,
    "depth_of_discharge_pct": 60.0,
}


def test_ct01_diagnostico_nominal_valido(client):
    """CT01: Partição válida interior deve retornar HTTP 200 e persistir o diagnóstico."""
    resposta = client.post("/api/v1/predict", json=PAYLOAD_VALIDO_BASE)
    assert resposta.status_code == 200

    corpo = resposta.get_json()
    assert corpo["prediction_label"] in ("healthy", "degraded")
    assert 0.0 <= corpo["probability_degraded"] <= 1.0
    assert "id" in corpo


def test_ct02_valor_limite_inferior_valido(client):
    """CT02: Fronteira inferior exata de todos os 6 atributos deve ser aceita (HTTP 200)."""
    payload = {
        "cycle_count": 0,
        "battery_temp_c": -20.0,
        "internal_resistance_mohm": 1.0,
        "fast_charge_pct": 0.0,
        "avg_c_rate": 0.05,
        "depth_of_discharge_pct": 5.0,
    }
    resposta = client.post("/api/v1/predict", json=payload)
    assert resposta.status_code == 200


def test_ct03_valor_limite_superior_valido(client):
    """CT03: Fronteira superior exata de todos os 6 atributos deve ser aceita (HTTP 200)."""
    payload = {
        "cycle_count": 5000,
        "battery_temp_c": 65.0,
        "internal_resistance_mohm": 250.0,
        "fast_charge_pct": 100.0,
        "avg_c_rate": 5.0,
        "depth_of_discharge_pct": 100.0,
    }
    resposta = client.post("/api/v1/predict", json=payload)
    assert resposta.status_code == 200


def test_ct04_valor_limite_inferior_invalido_ciclos(client):
    """CT04: cycle_count = -1 (< 0) deve ser bloqueado com HTTP 422."""
    payload = copy.deepcopy(PAYLOAD_VALIDO_BASE)
    payload["cycle_count"] = -1
    resposta = client.post("/api/v1/predict", json=payload)
    assert resposta.status_code == 422


def test_ct05_valor_limite_superior_invalido_fast_charge(client):
    """CT05: fast_charge_pct = 100.1 (> 100.0) deve ser bloqueado com HTTP 422."""
    payload = copy.deepcopy(PAYLOAD_VALIDO_BASE)
    payload["fast_charge_pct"] = 100.1
    resposta = client.post("/api/v1/predict", json=payload)
    assert resposta.status_code == 422


def test_ct06_valor_limite_inferior_invalido_resistencia(client):
    """CT06: internal_resistance_mohm = 0.9 (< 1.0) deve ser bloqueado com HTTP 422."""
    payload = copy.deepcopy(PAYLOAD_VALIDO_BASE)
    payload["internal_resistance_mohm"] = 0.9
    resposta = client.post("/api/v1/predict", json=payload)
    assert resposta.status_code == 422


def test_ct07_valor_limite_superior_invalido_dod(client):
    """CT07: depth_of_discharge_pct = 100.1 (> 100.0) deve ser bloqueado com HTTP 422."""
    payload = copy.deepcopy(PAYLOAD_VALIDO_BASE)
    payload["depth_of_discharge_pct"] = 100.1
    resposta = client.post("/api/v1/predict", json=payload)
    assert resposta.status_code == 422


def test_ct08_particao_invalida_tipo_dado_string(client):
    """CT08: String não numérica em atributo contínuo deve retornar HTTP 422."""
    payload = copy.deepcopy(PAYLOAD_VALIDO_BASE)
    payload["battery_temp_c"] = "alta"
    resposta = client.post("/api/v1/predict", json=payload)
    assert resposta.status_code == 422


def test_ct09_consulta_historico_diagnosticos(client):
    """CT09: Endpoint GET deve retornar os diagnósticos persistidos no SQLite."""
    resposta = client.get("/api/v1/predictions")
    assert resposta.status_code == 200
    corpo = resposta.get_json()
    assert "predictions" in corpo
    assert len(corpo["predictions"]) >= 1
