"""Estimación para áreas pequeñas con el modelo de Fay-Herriot (REML)."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from territorioMX._comun import alto, avisar, como_lista, pl, y_lista

from ._base import numero_seguro
from ._diseno import calificar


def estimar_areas(directas, covariables, area=None, estimacion="estimacion", error="error_estandar", areas=None, mensajes=True):
    """Mejora estimaciones de municipios con poca muestra apoyándose en covariables.

    directas: la salida de estimar(). covariables: columnas suyas, o de contextoMX si la clave es municipal.
    areas="todas" también predice los municipios sin muestra.
    """
    covariables = como_lista(covariables)
    area = area or next(c for c in ("cvegeo", "area", "cve_ent", directas.columns[0]) if c in directas.columns)
    for v in (area, estimacion, error):
        if v not in directas.columns:
            alto(f"No encontré la columna {v!r}.")
    propias = [c for c in covariables if c in directas.columns]
    faltan = [c for c in covariables if c not in propias]
    d = pd.DataFrame({"area": directas[area].astype(str), "y": numero_seguro(directas[estimacion], estimacion), "se": numero_seguro(directas[error], error), **{c: directas[c] for c in propias}})
    if directas[area].isna().any():
        alto(f"{area} tiene áreas sin nombre.")
    if d["area"].duplicated().any():
        alto(f"Hay áreas repetidas en directas: {y_lista(d.loc[d['area'].duplicated(), 'area'].unique()[:4])}.",
             "El modelo necesita una fila por área; si estimaste por más de una variable, filtra primero.")
    todas = isinstance(areas, str) and areas == "todas"
    base = list(dict.fromkeys(([] if todas or areas is None else [str(x) for x in como_lista(areas)]) + list(d["area"])))
    ctx = None
    if faltan:
        import contextoMX
        ctx = contextoMX.contexto_municipal
        malas = [c for c in faltan if c not in ctx.columns]
        if malas:
            alto(f"No encontré estas covariables en tus datos ni en contextoMX: {y_lista(malas)}.")
        if not set(d["area"]) <= set(ctx["cvegeo"]):
            alto(f"Para usar covariables de contextoMX, {area} debe ser la clave municipal de 5 dígitos.")
        if todas:
            base = list(ctx["cvegeo"])
    t = pd.DataFrame({"area": sorted(base)}).merge(d, on="area", how="left")
    if ctx is not None:
        t = t.merge(ctx[["cvegeo", *faltan]].rename(columns={"cvegeo": "area"}), on="area", how="left")
    X = np.column_stack([np.ones(len(t)), t[covariables].to_numpy(float)])
    con = ~np.isnan(X).any(1)
    y, se = t["y"].to_numpy(float), t["se"].to_numpy(float)
    m = con & ~np.isnan(y) & (se > 0)
    if m.sum() <= X.shape[1] + 2:
        alto("Hay muy pocas áreas con estimación directa válida para ajustar el modelo.")
    # Las covariables se escalan sólo para que la cuenta sea estable; los coeficientes salen en su unidad
    esc = np.r_[1, np.maximum(np.abs(X[m][:, 1:]).max(0), 1e-12)]
    Z, ym, D = X / esc, y[m], se[m] ** 2
    Zm = Z[m]

    def ajuste(s2):
        v = s2 + D
        A = Zm.T @ (Zm / v[:, None])
        be = np.linalg.solve(A, Zm.T @ (ym / v))
        r = ym - Zm @ be
        return -.5 * (np.log(v).sum() + np.linalg.slogdet(A)[1] + (r**2 / v).sum()), be, A
    vy = max(ym.var(ddof=1), 1e-8)
    s2 = minimize_scalar(lambda s: -ajuste(s)[0], bounds=(0, 10 * vy), method="bounded", options={"xatol": vy * 1e-9, "maxiter": 1000}).x
    _, be, A = ajuste(s2)
    inv = np.linalg.inv(A)
    g2 = np.einsum("ij,jk,ik->i", Z, inv, Z)
    eblup, mse = Z @ be, s2 + g2
    gamma = np.full(len(t), np.nan)
    g = s2 / (s2 + D)
    gamma[m] = g
    eblup[m] = g * ym + (1 - g) * eblup[m]
    mse[m] = g * D + (1 - g) ** 2 * g2[m] + 2 * D**2 / (s2 + D) ** 3 * (2 / (1 / (s2 + D) ** 2).sum())
    ee = np.sqrt(mse)
    out = pd.DataFrame({area: t["area"], "directa": y, "ee_directa": se, "cv_directa": 100 * se / np.abs(y), "eblup": eblup, "ee_eblup": ee, "cv_eblup": 100 * ee / np.abs(eblup),
                        "gamma": gamma, "tipo": np.select([m, con], ["modelo", "sintética"], None), "precision": calificar(100 * ee / np.abs(eblup))})
    out.attrs["modelo"] = {"coeficientes": dict(zip(["intercepto", *covariables], (be / esc).tolist())), "ee_coeficientes": dict(zip(["intercepto", *covariables], (np.sqrt(np.diag(inv)) / esc).tolist())),
                           "varianza_area": float(s2), "n_areas": int(m.sum()), "correlacion": float(np.corrcoef(ym, Zm @ be)[0, 1])}
    if mensajes:
        k = len(covariables)
        cd, ce = out["cv_directa"][m], out["cv_eblup"][m]
        avisar(True, "✔", f"Modelo de Fay-Herriot con {m.sum()} áreas con muestra y {k} {pl(k, 'covariable', 'covariables')}.")
        avisar(True, "ℹ", f"El coeficiente de variación bajó {round(100 * np.nanmedian(1 - ce / cd))} % en la mediana de las áreas; las de precisión baja pasaron de {(cd > 30).sum()} a {(ce > 30).sum()}.")
        nulas, vacias = int((con & ~m & ~np.isnan(y)).sum()), int((~con).sum())
        if nulas:
            avisar(True, "!", f"{nulas} {pl(nulas, 'área con muestra no tiene', 'áreas con muestra no tienen')} error estándar utilizable y no {pl(nulas, 'entró', 'entraron')} al ajuste: su resultado viene sólo del modelo.")
        if vacias:
            avisar(True, "!", f"{vacias} {pl(vacias, 'área quedó', 'áreas quedaron')} sin estimación porque falta alguna covariable.")
        ns = int((con & np.isnan(y)).sum())
        if ns:
            avisar(True, "!", f"{ns} {pl(ns, 'área sin muestra recibió', 'áreas sin muestra recibieron')} la predicción del modelo: depende por completo de las covariables.")
    return out
