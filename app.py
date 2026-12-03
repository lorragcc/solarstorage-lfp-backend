"""Aplicação principal Flask-OpenAPI3 do módulo SolarStorage LFP-Health ML."""

from flask import redirect
from flask_cors import CORS
from flask_openapi3 import OpenAPI, Info
from model.prediction import init_db
from controllers.prediction_controller import prediction_bp

info = Info(
    title="SolarStorage — LFP Battery Health API",
    version="1.0.0",
    description=(
        "API de diagnóstico preditivo do Estado de Saúde (SoH) de bancos de baterias "
        "LiFePO4 integrada ao ecossistema SolarStorage."
    ),
)

app = OpenAPI(__name__, info=info)
CORS(app)

init_db()
app.register_api(prediction_bp)


@app.get("/", doc_ui=False)
def home():
    """Redireciona a raiz para a documentação interativa Swagger."""
    return redirect("/openapi/swagger")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
