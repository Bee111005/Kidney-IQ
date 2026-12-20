"""Flask application factory mounting modular API Blueprints and the Nephrology Lab UI."""
from pathlib import Path
from flask import Flask, send_from_directory
from flask_cors import CORS

from ckd_engine.predictor import CKDPredictor
from .routes import api_bp

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def create_app() -> Flask:
    app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")
    CORS(app)
    app.config["CKD_PREDICTOR"] = CKDPredictor()
    app.register_blueprint(api_bp)

    @app.route("/")
    def root():
        return send_from_directory(str(WEB_DIR), "index.html")

    @app.route("/<path:filename>")
    def static_files(filename):
        return send_from_directory(str(WEB_DIR), filename)

    return app
