import os
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PIL import Image

from core.equation_solver import solve_expression
from core.model_inference import Pix2TexRecognizer, RecognitionResult, _normalize_latex_output
from core.preprocessing import preprocess_image


def test_ode_in_t_fractional():
    res = solve_expression(r"\frac{dy}{dt} + 2y = 0")
    assert res.kind == "equation"
    assert len(res.solutions) == 1
    assert "y(t)" in res.solutions[0]
    assert "exp(-2*t)" in res.solutions[0]


def test_ode_in_t_differential_form():
    res = solve_expression(r"dy + 2y dt = 0")
    assert res.kind == "equation"
    assert len(res.solutions) == 1
    assert "y(t)" in res.solutions[0]
    assert "exp(-2*t)" in res.solutions[0]


def test_system_with_left_brace_array():
    res = solve_expression(r"\left\{ \begin{array}{l} x + y = 5 \\ x - y = 1 \end{array} \right.")
    assert res.kind == "system"
    assert res.solutions == ["x = 3, y = 2"]


def test_trig_with_pi_and_operatorname():
    res1 = solve_expression(r"\sin(\pi/2)")
    assert res1.kind == "expression"
    assert res1.simplified == "1"

    res2 = solve_expression(r"\operatorname{cos}(\pi)")
    assert res2.kind == "expression"
    assert res2.simplified == "-1"


def test_calculus_expressions_evaluated():
    deriv = solve_expression(r"\frac{d}{dx}(x^3)")
    assert deriv.kind == "expression"
    assert deriv.simplified == "3*x**2"

    integ = solve_expression(r"\int x^2 \, dx")
    assert integ.kind == "expression"
    assert integ.simplified == "x**3/3"

    lim = solve_expression(r"\lim_{x \to 0} \frac{\sin x}{x}")
    assert lim.kind == "expression"
    assert lim.simplified == "1"


def test_constant_equations():
    true_eq = solve_expression(r"2 + 2 = 4")
    assert true_eq.kind == "equation"
    assert true_eq.solutions == ["True (identity)"]

    false_eq = solve_expression(r"1 = 2")
    assert false_eq.kind == "equation"
    assert false_eq.solutions == []


def test_rgba_transparent_png_preserves_ink():
    # Black ink on transparent background
    rgba_dark = np.zeros((120, 320, 4), dtype=np.uint8)
    cv2.putText(rgba_dark, "x+1=2", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0, 255), 3)
    _, buf = cv2.imencode(".png", rgba_dark)
    res = preprocess_image(buf.tobytes())
    arr = np.array(res.pil_image)
    assert arr.min() < 50
    assert arr.max() > 200

    # White ink on transparent background
    rgba_light = np.zeros((120, 320, 4), dtype=np.uint8)
    cv2.putText(rgba_light, "x+1=2", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255, 255), 3)
    _, buf2 = cv2.imencode(".png", rgba_light)
    res2 = preprocess_image(buf2.tobytes())
    arr2 = np.array(res2.pil_image)
    assert arr2.min() < 50
    assert arr2.max() > 200


def test_normalize_latex_preserves_functions():
    assert _normalize_latex_output(r"\operatorname{sin}(x) + \mathrm{d}x") == r"\sin(x) + dx"


def test_trocr_empty_fallback_keeps_pix2tex_result():
    rec = Pix2TexRecognizer()
    rec._model = MagicMock(return_value="x^2 - 4 = 0")
    mock_trocr = MagicMock()
    mock_trocr.recognize.return_value = RecognitionResult(latex="", confidence=0.8, samples=[""])
    with patch("core.model_inference.TrOCRMathRecognizer.get_instance", return_value=mock_trocr):
        img = Image.new("RGB", (100, 40), "white")
        # Low quality_score forces confidence < 0.55 when agreement=1.0? 0.6*1 + 0.4*0 = 0.6;
        # use suspicious artifact via \lambda or test normal return:
        rec._model.return_value = r"\lambda + 1 = 2"
        out = rec.recognize(img, num_samples=1, quality_score=0.9)
    assert out.latex == r"\lambda + 1 = 2"


def test_app_rejects_non_dict_json_with_400(monkeypatch):
    monkeypatch.setenv("FLASK_ENV", "testing")
    from app import create_app

    test_app = create_app()
    client = test_app.test_client()
    resp = client.post("/api/recognize", json=[1, 2, 3])
    assert resp.status_code == 400
    assert resp.get_json()["stage"] == "input"

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"
