
from flask import (
    Flask,
    render_template,
    request,
    jsonify
)

from werkzeug.exceptions import RequestEntityTooLarge

from inference import (
    WasteClassifier,
    InvalidImageError,
    MAX_FILE_BYTES
)


def create_app(classifier=None):

    app = Flask(__name__)

    # Allow multipart request overhead.
    app.config["MAX_CONTENT_LENGTH"] = (
        MAX_FILE_BYTES + 1024 * 1024
    )

    # Load the model once at application startup.
    classifier = (
        classifier
        if classifier is not None
        else WasteClassifier()
    )

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():

        return jsonify({
            "status": "ready",
            "model": "ResNet-18",
            "device": "cpu",
            "classes": classifier.classes,
            "threshold": classifier.threshold
        })

    @app.post("/api/predict")
    def predict():

        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "Please select an image."
            }), 400

        uploaded_file = request.files["image"]

        if not uploaded_file.filename:
            return jsonify({
                "success": False,
                "error": "No image was selected."
            }), 400

        try:

            image_bytes = uploaded_file.read(
                MAX_FILE_BYTES + 1
            )

            result = classifier.predict_bytes(
                image_bytes
            )

            return jsonify({
                "success": True,
                **result
            }), 200

        except InvalidImageError as error:

            return jsonify({
                "success": False,
                "error": str(error)
            }), 400

        except Exception:

            app.logger.exception(
                "Prediction failed."
            )

            return jsonify({
                "success": False,
                "error": (
                    "Prediction could not be completed. "
                    "Please try another image."
                )
            }), 500

    @app.errorhandler(RequestEntityTooLarge)
    def file_too_large(error):

        return jsonify({
            "success": False,
            "error": "Image must be smaller than 10 MB."
        }), 413

    @app.after_request
    def security_headers(response):

        response.headers[
            "X-Content-Type-Options"
        ] = "nosniff"

        response.headers[
            "X-Frame-Options"
        ] = "DENY"

        response.headers[
            "Content-Security-Policy"
        ] = (
            "default-src 'self'; "
            "img-src 'self' blob: data:; "
            "style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; "
            "connect-src 'self'; "
            "object-src 'none'; "
            "base-uri 'self'"
        )

        response.headers[
            "Cache-Control"
        ] = "no-store"

        return response

    return app


if __name__ == "__main__":

    app = create_app()

    print("=" * 55)
    print("EcoSort AI")
    print("Model: ResNet-18")
    print("Device: CPU")
    print("Application: http://127.0.0.1:5000")
    print("=" * 55)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
