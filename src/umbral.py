"""Calibración del umbral de confianza con datos de validación (conocidos + desconocidos)."""
from __future__ import annotations

import numpy as np


def tasas(conf: np.ndarray, correcto: np.ndarray, conocidos: np.ndarray, tau: float) -> tuple[float, float]:
    """(conocidos aceptados y bien clasificados, desconocidos rechazados) para un umbral tau."""
    acepta = conf >= tau
    ok = float((acepta & correcto)[conocidos].mean()) if conocidos.any() else float("nan")
    rech = float((~acepta)[~conocidos].mean()) if (~conocidos).any() else float("nan")
    return ok, rech


def calibrar_umbral(puntajes: np.ndarray, y: np.ndarray, percentil: float = 5.0) -> tuple[float, dict]:
    """puntajes: (N, C); y: (N,) índice de clase o -1 para desconocidos.

    Criterio con desconocidos: maximizar J = (tasa de conocidos aceptados correctamente +
    tasa de desconocidos rechazados) / 2. Entre los umbrales empatados se toma el del medio, que
    deja el mayor margen a ambos lados.
    Sin desconocidos: percentil bajo de la confianza de los aciertos de validación.
    """
    pred, conf = puntajes.argmax(1), puntajes.max(1)
    conocidos = y >= 0
    correcto = (pred == y) & conocidos
    grilla = np.linspace(conf.min() - 1e-3, conf.max() + 1e-3, 300)
    curva = [(float(t), *tasas(conf, correcto, conocidos, t)) for t in grilla]

    if (~conocidos).sum() == 0:
        base = conf[correcto] if correcto.any() else conf[conocidos]
        tau = float(np.percentile(base, percentil))
        ok, _ = tasas(conf, correcto, conocidos, tau)
        return tau, {"criterio": f"percentil {percentil} de aciertos (sin desconocidos)",
                     "tasa_conocidos_ok": ok, "tasa_desconocidos_rechazados": None, "J": None,
                     "curva": curva}

    valores = np.unique(conf)
    candidatos = np.concatenate([[valores[0] - 1e-3], (valores[:-1] + valores[1:]) / 2, [valores[-1] + 1e-3]])
    J = np.array([np.mean(tasas(conf, correcto, conocidos, t)) for t in candidatos])
    optimos = candidatos[np.isclose(J, J.max())]
    tau = float(optimos[len(optimos) // 2])
    ok, rech = tasas(conf, correcto, conocidos, tau)
    return tau, {"criterio": "máximo J = (conocidos ok + desconocidos rechazados)/2 en validación",
                 "tasa_conocidos_ok": ok, "tasa_desconocidos_rechazados": rech, "J": float(J.max()),
                 "curva": curva}
