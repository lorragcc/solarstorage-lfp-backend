"""Testes funcionais caixa-preta (Classes de Equivalência e Valor Limite) na API LFP."""

import copy

PAYLOAD_VALIDO_BASE = {
    "cycle_count": 250,
    "battery_temp_c": 24.0,
    "internal_resistance_mohm": 12.5,
    "fast_charge_pct": 10.0,
    "avg_c_rate": 0.75,
    "depth_of_discharge_pct": 45.0,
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
        "battery_temp_c": -30.0,
        "internal_resistance_mohm": 1.0,
        "fast_charge_pct": 0.0,
        "avg_c_rate": 0.01,
        "depth_of_discharge_pct": 5.0,
    }
    resposta = client.post("/api/v1/predict", json=payload)
    assert resposta.status_code == 200


def test_ct03_valor_limite_superior_valido(client):
    """CT03: Fronteira superior exata de todos os 6 atributos deve ser aceita (HTTP 200)."""
    payload = {
        "cycle_count": 5000,
        "battery_temp_c": 90.0,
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


def test_ct10_editar_diagnostico_recalcula_predicao(client):
    """CT10: PUT por ID deve atualizar os atributos e recalcular o estado LFP."""
    criado = client.post("/api/v1/predict", json=PAYLOAD_VALIDO_BASE).get_json()
    diag_id = criado["id"]

    payload_degradado = {
        "cycle_count": 3100,
        "battery_temp_c": 46.5,
        "internal_resistance_mohm": 88.0,
        "fast_charge_pct": 82.0,
        "avg_c_rate": 2.80,
        "depth_of_discharge_pct": 92.0,
    }
    resp_put = client.put(f"/api/v1/predictions/{diag_id}", json=payload_degradado)
    assert resp_put.status_code == 200

    atualizado = resp_put.get_json()
    assert atualizado["id"] == diag_id
    assert atualizado["cycle_count"] == 3100
    assert atualizado["prediction_label"] == "degraded"


def test_ct11_editar_diagnostico_inexistente_retorna_404(client):
    """CT11: PUT para ID inexistente deve retornar HTTP 404."""
    resposta = client.put("/api/v1/predictions/999999", json=PAYLOAD_VALIDO_BASE)
    assert resposta.status_code == 404


def test_ct12_excluir_diagnostico_por_id(client):
    """CT12: DELETE por ID deve remover apenas o registro alvo (HTTP 200 e depois 404)."""
    criado = client.post("/api/v1/predict", json=PAYLOAD_VALIDO_BASE).get_json()
    diag_id = criado["id"]

    resp_del = client.delete(f"/api/v1/predictions/{diag_id}")
    assert resp_del.status_code == 200

    resp_del_novamente = client.delete(f"/api/v1/predictions/{diag_id}")
    assert resp_del_novamente.status_code == 404
