"""T10 – API demo: đăng ký và xác thực chữ ký.

Chạy: ``python -m app.server`` rồi mở http://127.0.0.1:8000
Ký bằng điện thoại cùng mạng Wi-Fi: thêm ``--host 0.0.0.0`` (API không có đăng nhập, chỉ bật khi demo).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, FiniteFloat, StringConstraints

from src.demo_system import METHODS, N_ENROLL, Calibration, SignatureError, enroll, from_strokes, verify

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR.parent / "models" / "demo"        # chữ ký là dữ liệu sinh trắc: thư mục này không lên git

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
Point = Annotated[list[FiniteFloat], Field(min_length=3, max_length=4)]      # x, y, t (ms)[, pressure]
Strokes = Annotated[list[Annotated[list[Point], Field(max_length=40000)]], Field(max_length=200)]
Method = Literal["dtw", "hmm", "fusion"]
Threshold = Annotated[float, Field(ge=0, le=1)]


class EnrollIn(BaseModel):
    user: Name
    signatures: Annotated[list[Strokes], Field(min_length=N_ENROLL, max_length=N_ENROLL)]
    overwrite: bool = False


class VerifyIn(BaseModel):
    user: Name
    signature: Strokes
    method: Method = "fusion"
    threshold: Threshold | None = None               # None: ngưỡng riêng của người này, hoặc mặc định


class ThresholdIn(BaseModel):
    user: Name
    method: Method
    threshold: Threshold | None                      # None: quay về mặc định


class UserIn(BaseModel):
    user: Name


# ---------------------------------------------------------------------------
# Lưu mẫu: mỗi người một file JSON
# ---------------------------------------------------------------------------

def _path(user: str) -> Path:
    key = unicodedata.normalize("NFC", user).casefold()
    return DATA_DIR / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"


def _read(path: Path, cal: Calibration) -> dict[str, Any]:
    """Đọc một người. Mẫu của phiên bản mô hình cũ được tính lại từ nét ký đã lưu; ngưỡng riêng cũ
    bị bỏ vì thang điểm đã đổi."""
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec["template"].get("model") != cal.model:
        sigs = [from_strokes(s, i) for i, s in enumerate(rec["strokes"], 1)]
        rec["template"], rec["thresholds"] = enroll(sigs, cal), {}
        _save(rec)
    return rec


def _load(user: str) -> dict[str, Any]:
    try:
        return _read(_path(user), Calibration.load())
    except FileNotFoundError:
        raise HTTPException(404, f"Chưa có người dùng “{user}”") from None


def _save(rec: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = _path(rec["user"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _public(rec: dict[str, Any]) -> dict[str, Any]:
    return {"user": rec["user"], "created": rec["created"], "thresholds": rec["thresholds"]}


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

app = FastAPI(title="Xác thực chữ ký tay trực tuyến")


@app.exception_handler(SignatureError)
def _bad_signature(_: Request, e: SignatureError) -> JSONResponse:
    return JSONResponse({"detail": str(e)}, status_code=422)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(APP_DIR / "static" / "index.html")


@app.get("/config")
def config() -> dict[str, Any]:
    cal = Calibration.load()
    return {"n_enroll": N_ENROLL, "methods": cal.methods, "weights": cal.weights}


@app.get("/users")
def users() -> list[dict[str, Any]]:
    cal = Calibration.load()
    recs = [_read(p, cal) for p in DATA_DIR.glob("*.json")]
    return sorted(map(_public, recs), key=lambda r: r["user"].casefold())


@app.post("/enroll")
def enroll_user(body: EnrollIn) -> dict[str, Any]:
    if not body.overwrite and _path(body.user).exists():
        raise HTTPException(409, f"“{body.user}” đã đăng ký")
    sigs = []
    for i, strokes in enumerate(body.signatures, 1):
        try:
            sigs.append(from_strokes(strokes, i))
        except SignatureError as e:
            raise SignatureError(f"Chữ ký {i}: {e}") from None
    rec = {"user": body.user, "created": datetime.now().isoformat(timespec="seconds"),
           "thresholds": {}, "strokes": body.signatures, "template": enroll(sigs)}
    _save(rec)
    return _public(rec)


@app.post("/verify")
def verify_user(body: VerifyIn) -> dict[str, Any]:
    rec = _load(body.user)
    cal = Calibration.load()
    thr = body.threshold if body.threshold is not None else rec["thresholds"].get(body.method)
    res = verify(rec["template"], from_strokes(body.signature), body.method, thr, cal)
    res["thresholds"] = {m: rec["thresholds"].get(m, cal.methods[m]["threshold"]) for m in METHODS}
    res["thresholds"][body.method] = res["threshold"]
    return {"user": rec["user"], **res}


@app.post("/threshold")
def set_threshold(body: ThresholdIn) -> dict[str, Any]:
    rec = _load(body.user)
    if body.threshold is None:
        rec["thresholds"].pop(body.method, None)
    else:
        rec["thresholds"][body.method] = body.threshold
    _save(rec)
    return _public(rec)


@app.post("/samples")
def samples(body: UserIn) -> dict[str, Any]:
    """Nét ký của các mẫu đăng ký, để hiện mẫu khi thử ký giả."""
    rec = _load(body.user)
    return {"user": rec["user"], "signatures": rec["strokes"]}


@app.post("/delete")
def delete_user(body: UserIn) -> dict[str, str]:
    _load(body.user)
    _path(body.user).unlink()
    return {"deleted": body.user}


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser(description="Demo xác thực chữ ký")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    Calibration.load()                               # báo lỗi sớm nếu thiếu file hiệu chuẩn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
