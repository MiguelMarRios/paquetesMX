"""Auditorías de la ASF, finanzas de municipios y estados (INEGI) y presupuesto federal.

    import cuentapublicaMX as cp
    cp.obtener_auditorias([2022, 2023, 2024], estado="Puebla", sumar=True)
    cp.obtener_finanzas(2023, estado="Nuevo León")

Un monto observado es un daño que la ASF presume. No es un desvío probado. Un municipio que no aparece puede no haber sido auditado.
"""
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

import territorioMX as tx
from eleccionesMX import _filtra, _lista
from territorioMX._comun import ErrorMx, avisar

__version__ = "0.5.3"
__all__ = ["obtener_auditorias", "obtener_finanzas", "obtener_gasto_estados", "obtener_presupuesto", "descargar_asf", "ErrorMx"]
_N = ["auditorias", "acciones", "pliegos", "observado", "concluido", "en_seguimiento", "en_investigacion"]
_TABLAS = ["auditorias_municipio", "auditorias_estado", "finanzas_municipio", "finanzas_estado", "gasto_estados", "presupuesto_federal"]


@lru_cache(maxsize=None)
def _t(n):
    return pd.read_csv(Path(__file__).parent / "datos" / f"{n}.csv.gz", dtype={"cvegeo": str, "cve_ent": str, "ramo": str})


def __getattr__(n):
    if n in _TABLAS:
        return _t(n).copy()
    raise AttributeError(f"cuentapublicaMX no tiene {n!r}")


def _anios(anio, d):
    a = [int(d.anio.max())] if anio is None else list(anio) if hasattr(anio, "__iter__") else [anio]
    if not set(a) <= set(d.anio):
        raise ErrorMx(f"Hay datos de {d.anio.min()} a {d.anio.max()}")
    return a


def _nombra(d):
    m = tx.municipios.set_index("cvegeo")
    d = d.copy()
    if "cve_ent" in d:
        d.insert(list(d.columns).index("cve_ent") + 1, "nombre_estado", [tx.as_nombre_estado(e) for e in d.cve_ent])
        return d, d.cve_ent.map(m.poblacion.groupby(m.index.str[:2]).sum())
    d.insert(2, "nombre_estado", d.cvegeo.str[:2].map({e: tx.as_nombre_estado(e) for e in d.cvegeo.str[:2].unique()}))
    d.insert(3, "nombre_municipio", d.cvegeo.map(m.nombre_municipio))
    return d, d.cvegeo.map(m.poblacion)


def _estados(d, estado):
    return d if estado is None else d[d.cve_ent.isin([tx.as_cve_ent(x) for x in _lista(estado)])]


def obtener_gasto_estados(anio=None, trimestre=4, estado=None, formato="porcentaje"):
    """En qué gasta cada gobierno estatal, 2023 a 2026. Cada trimestre trae lo acumulado desde enero. De 2026 hay hasta el 3."""
    d = _t("gasto_estados")
    d = _estados(d[d.anio.isin(_anios(2025 if anio is None else anio, d)) & d.trimestre.isin(_lista(trimestre))], estado)
    if d.empty:
        raise ErrorMx("No hay datos de ese trimestre. De 2026 usa trimestre=3")
    if (d.cve_ent == "15").any():
        avisar(True, "!", "Del Estado de México sólo viene el Poder Ejecutivo: no lo compares directo con los demás.")
    d, pob = _nombra(d)
    ing = ["impuestos", "financiamiento"]
    gas = [c for c in d if c not in ing + ["anio", "trimestre", "cve_ent", "nombre_estado", "ingreso_total", "gasto_total"]]
    if formato == "porcentaje":
        for L, t in ((ing, "ingreso_total"), (gas, "gasto_total")):
            for c in L:
                d[c] = (100 * d[c] / d[t].where(d[t] > 0)).round(1)
    elif formato == "por_habitante":
        for c in ing + gas + ["ingreso_total", "gasto_total"]:
            d[c] = (d[c] / pob).round(1)
    return d.reset_index(drop=True)


def obtener_presupuesto(anio=None):
    """Presupuesto federal aprobado por ramo, 2025 a 2027. Con dos años, los compara sin descontar inflación."""
    p = _t("presupuesto_federal")
    a = sorted(_anios(anio, p))
    if len(a) > 2:
        raise ErrorMx("Da uno o dos años")
    if len(a) == 1:
        d = p[p.anio == a[0]].copy()
        d["pct"] = (100 * d.monto / d.monto.sum()).round(2)
        return d.sort_values("monto", ascending=False).reset_index(drop=True)
    x, y = (p[p.anio == k].set_index("ramo") for k in a)
    d = x[["nombre", "monto"]].join(y[["nombre", "monto"]], how="outer", lsuffix=f"_{a[0]}", rsuffix=f"_{a[1]}")
    d.insert(0, "nombre", d.pop(f"nombre_{a[1]}").fillna(d.pop(f"nombre_{a[0]}")))
    d["cambio"] = d[f"monto_{a[1]}"] - d[f"monto_{a[0]}"]
    d["cambio_pct"] = (100 * d.cambio / d[f"monto_{a[0]}"].abs().where(lambda v: v > 0)).round(1)
    return d.sort_values("cambio", ascending=False).reset_index()


def obtener_auditorias(anio=None, estado=None, municipio=None, nivel="municipio", sumar=False):
    """Montos observados por la ASF en gasto federalizado, en pesos. Sin año: 2024, la última cuenta completa. sumar=True junta los años que pidas."""
    d = _t("auditorias_municipio" if nivel == "municipio" else "auditorias_estado")
    a = _anios(2024 if anio is None else anio, d)
    if 2025 in a:
        avisar(True, "!", "La cuenta pública 2025 está incompleta: sólo trae las dos primeras entregas. No la compares con otros años.")
    d = d[d.anio.isin(a)]
    if nivel == "municipio":
        d = _filtra(d, estado, municipio)
    elif estado is not None:
        d = d[d.cve_ent.isin([tx.as_cve_ent(x) for x in _lista(estado)])]
    if d.empty:
        avisar(True, "!", "La ASF no tiene acciones ahí en esos años. Puede que no lo haya auditado.")
        return d
    k = ["cvegeo"] if nivel == "municipio" else ["cve_ent", "quien"]
    if sumar:
        d = d.groupby(k)[_N].sum().reset_index()
        d.insert(0, "anio", f"{min(a)}-{max(a)}" if len(a) > 1 else a[0])
    if nivel == "municipio":
        d, pob = _nombra(d)
    else:
        d = d.copy(); d.insert(2, "nombre_estado", [tx.as_nombre_estado(e) for e in d.cve_ent])
    d["por_aclarar"] = d.en_seguimiento + d.en_investigacion
    d["pct_sin_aclarar"] = (100 * d.por_aclarar / d.observado.where(d.observado > 0)).round(1)
    if nivel == "municipio":
        d["por_aclarar_hab"] = (d.por_aclarar / pob).round(1)
    return d.sort_values("por_aclarar", ascending=False, kind="stable").reset_index(drop=True)


def obtener_finanzas(anio=None, estado=None, municipio=None, formato="porcentaje", nivel="municipio"):
    """Ingresos y gastos anuales de municipios o de gobiernos estatales (nivel="estado"), 2019 a 2023. formato: porcentaje, por_habitante o pesos."""
    d = _t("finanzas_municipio" if nivel == "municipio" else "finanzas_estado")
    d = d[d.anio.isin(_anios(anio, d))]
    d = _filtra(d, estado, municipio) if nivel == "municipio" else _estados(d, estado)
    if d.empty:
        avisar(True, "!", "Ese lugar no reportó en esos años.")
        return d
    d, pob = _nombra(d)
    pr = ["impuestos", "derechos", "productos", "aprovechamientos", "mejoras"]
    d["ingresos_propios"] = d[pr].sum(axis=1, min_count=1)
    ing = pr + ["participaciones", "aportaciones", "financiamiento", "ingresos_propios"]
    gas = [c for c in d if c not in ing + ["anio", "cvegeo", "cve_ent", "nombre_estado", "nombre_municipio", "ingreso_total", "gasto_total"]]
    if formato == "porcentaje":
        for L, t in ((ing, "ingreso_total"), (gas, "gasto_total")):
            for c in L:
                d[c] = (100 * d[c] / d[t].where(d[t] > 0)).round(1)
    elif formato == "por_habitante":
        for c in ing + gas + ["ingreso_total", "gasto_total"]:
            d[c] = (d[c] / pob).round(1)
    return d.reset_index(drop=True)


_R = [re.compile(r"por\s+(?:un|el)\s+(?:monto|importe|total)[^0-9$]{0,60}\$?\s*([\d,]+(?:\.\d+)?)"), re.compile(r"\$\s*([\d,]+(?:\.\d+)?)"), re.compile(r"([\d,]{4,}(?:\.\d+)?)\s*(?:de\s+)?pesos")]


def _monto(t):
    for r in _R:
        q = r.search(str(t))
        if q and q[1].replace(",", "").replace(".", ""):
            resto = str(t)[q.end():]
            return float(q[1].replace(",", "")) * (1e3 if re.match(r"\s*(de\s+)?miles de pesos", resto) else 1e6 if re.match(r"\s*millones de pesos", resto) else 1)
    return None


def descargar_asf(archivo=None, desde=2016):
    """Baja el detalle público de la ASF (unos 25 MB), con el texto de cada acción y el monto de cada pliego."""
    if archivo is None:
        import tempfile
        import urllib.request
        archivo = str(Path(tempfile.mkdtemp()) / "asf.zip")
        urllib.request.urlretrieve("https://datos.asf.gob.mx/exportar", archivo)
    d = pd.read_csv(archivo, encoding="utf-8-sig", dtype=str)
    d.columns = ["anio_ejecucion", "anio", "grupo", "sector", "ente", "estado", "tipo_auditoria", "numero", "titulo", "universo_miles", "muestra_miles", "dirigida_a", "tipo_accion", "clave", "superveniente", "texto", "estatus"][:len(d.columns)]
    d["anio"] = d.anio.astype(int)
    d = d[d.anio >= desde].reset_index(drop=True)
    d["monto"] = d.texto.where(d.tipo_accion == "Pliego de Observaciones").map(_monto, na_action="ignore")
    return d
