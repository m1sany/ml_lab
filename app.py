"""FastAPI-приложение для классификации изображений Fashion-MNIST."""

import base64
from contextlib import asynccontextmanager
from io import BytesIO
import json
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.datastructures import Headers
from tensorflow import keras


ROOT = Path(__file__).resolve().parent
SIDE = 28
MAX_UPLOAD = 10 * 1024 * 1024
MAX_REQUEST = MAX_UPLOAD + 64 * 1024  # Место для служебных полей multipart.
TOO_LARGE = "Файл превышает 10 МБ. Выберите изображение меньшего размера."
MAX_PIXELS = 16_000_000
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP")


def has_light_background(image):
    """Проверить яркость и прозрачность по периметру уменьшенной копии."""
    estimate = image.resize((12, 12), Image.Resampling.BOX)
    border = np.ones((12, 12), dtype=bool)
    border[1:-1, 1:-1] = False
    light = (np.asarray(estimate.getchannel("A")) > 220) & (
        np.asarray(estimate.convert("L")) > 175
    )
    return bool(light[border].mean() > 0.7)


def prepare_image(stream, invert=None):
    """Вернуть пиксели 28×28 и фактически использованную инверсию."""
    with Image.open(stream, formats=IMAGE_FORMATS) as uploaded:
        if uploaded.width * uploaded.height > MAX_PIXELS:
            raise ValueError("Изображение слишком большое. Уменьшите его разрешение.")
        image = ImageOps.exif_transpose(uploaded).convert("RGBA")

    if invert is None:
        invert = has_light_background(image)

    scale = SIDE / max(image.size)
    size = tuple(max(1, round(axis * scale)) for axis in image.size)
    fitted = image.resize(size, Image.Resampling.LANCZOS)
    background = Image.new("RGBA", fitted.size, "white" if invert else "black")
    gray = Image.alpha_composite(background, fitted).convert("L")
    if invert:
        gray = ImageOps.invert(gray)

    canvas = Image.new("L", (SIDE, SIDE), 0)
    canvas.paste(gray, ((SIDE - gray.width) // 2, (SIDE - gray.height) // 2))
    return np.asarray(canvas, dtype=np.uint8), invert


class UploadSizeLimit:
    """Ограничить объём запроса до разбора загружаемого файла."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/api/predict":
            await self.app(scope, receive, send)
            return

        length = Headers(scope=scope).get("content-length", "")
        if length.isdecimal() and int(length) > MAX_REQUEST:
            await error_response(TOO_LARGE, 413)(scope, receive, send)
            return

        total = 0

        async def limited_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > MAX_REQUEST:
                raise HTTPException(status_code=413, detail=TOO_LARGE)
            return message

        await self.app(scope, limited_receive, send)


def error_response(message, status_code=400):
    return JSONResponse({"error": message}, status_code=status_code)


@asynccontextmanager
async def lifespan(app):
    app.state.model = keras.models.load_model(ROOT / "fashion_mnist.keras", compile=False)
    app.state.catalog = json.loads((ROOT / "fashion_data.json").read_text(encoding="utf-8"))
    app.state.samples = {sample["id"]: sample for sample in app.state.catalog["samples"]}
    yield


def create_app():
    app = FastAPI(title="Модельер · Fashion-MNIST", lifespan=lifespan)
    app.add_middleware(UploadSizeLimit)
    app.mount("/static", StaticFiles(directory=ROOT / "site"), name="static")

    def classify(pixels, invert=False):
        model_input = pixels.astype(np.float32).reshape(1, SIDE, SIDE, 1) / 255.0
        scores = app.state.model(model_input, training=False).numpy()[0]
        top_ids = np.argsort(-scores, kind="stable")[:3]
        labels = app.state.catalog["classes"]
        return {
            "pixels": base64.b64encode(pixels.tobytes()).decode("ascii"),
            "invert": invert,
            "ranking": [
                {"name": labels[index], "score": float(scores[index])} for index in top_ids
            ],
        }

    @app.get("/", response_class=FileResponse, include_in_schema=False)
    def index():
        return FileResponse(ROOT / "site" / "index.html", media_type="text/html")

    @app.get("/api/catalog")
    def get_catalog():
        return app.state.catalog

    @app.get("/api/samples/{sample_id}")
    def classify_sample(sample_id: int):
        sample = app.state.samples.get(sample_id)
        if sample is None:
            return error_response("Тестовый пример не найден.", 404)
        pixels = np.frombuffer(base64.b64decode(sample["pixels"]), dtype=np.uint8)
        return classify(pixels)

    @app.exception_handler(413)
    async def file_too_large(_request, _error):
        return error_response(TOO_LARGE, 413)

    @app.post("/api/predict")
    def classify_upload(
        image: Annotated[UploadFile | None, File()] = None,
        invert: Annotated[str, Form()] = "auto",
    ):
        if image is None or not image.filename:
            return error_response("Выберите файл в формате PNG, JPEG или WebP.")
        invert_option = {"auto": None, "true": True, "false": False}
        if invert not in invert_option:
            return error_response("Недопустимое значение инверсии.")

        content = image.file.read(MAX_UPLOAD + 1)
        if len(content) > MAX_UPLOAD:
            return error_response(TOO_LARGE, 413)
        try:
            pixels, inverted = prepare_image(BytesIO(content), invert_option[invert])
        except Image.DecompressionBombError:
            return error_response("Изображение слишком большое. Уменьшите его разрешение.")
        except ValueError as error:
            return error_response(str(error))
        except (UnidentifiedImageError, OSError, SyntaxError):
            return error_response("Не удалось открыть изображение. Используйте PNG, JPEG или WebP.")

        return classify(pixels, inverted)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("FASHION_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
    )
