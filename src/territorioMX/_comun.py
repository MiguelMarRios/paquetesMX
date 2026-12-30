"""Piezas que comparten todos los paquetes: avisos, textos, claves y datos incluidos."""
import gzip
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


class ErrorMx(ValueError):
    """Un error explicado en español."""


def alto(texto, ayuda=None):
    raise ErrorMx(texto + (f"\n  {ayuda}" if ayuda else ""))


def avisar(mensajes, marca, texto):
    if mensajes:
        print(f"{marca} {texto}")


def pl(n, uno, varios):
    return uno if n == 1 else varios


def num(x):
    return f"{int(round(x)):,}"


def unicos(x):
    return list(dict.fromkeys(x))


def y_lista(x):
    x = unicos(str(v) for v in x)
    return "" if not x else x[0] if len(x) == 1 else ", ".join(x[:-1]) + " y " + x[-1]


def lista_corta(x, n=8):
    x = unicos(x)
    return y_lista(x) if len(x) <= n else ", ".join(map(str, x[:n])) + f" y {len(x) - n} más"


def lista_citada(x, n=6):
    x = unicos(str(v) for v in x if not vacio(v))
    t = y_lista(f"“{v}”" for v in x[:n])
    return t + (f" y {len(x) - n} más" if len(x) > n else "")


def vacio(v):
    return v is None or v is pd.NA or v is pd.NaT or (isinstance(v, float) and v != v) or str(v).strip() == ""


def sin_acentos(x):
    return "".join(c for c in unicodedata.normalize("NFD", x) if not unicodedata.combining(c))


def plano(x):
    """Minúsculas y sin acentos."""
    return sin_acentos(str(x)).lower()


def normalizar(x):
    """Minúsculas, sin acentos, sin signos y con un solo espacio."""
    return re.sub(r"[^a-z0-9]+", " ", plano(x)).strip()


def como_lista(x):
    if x is None:
        return []
    if isinstance(x, (str, int, float, np.integer, np.floating)):
        return [x]
    return list(x)


def cada_uno(x, f):
    """Aplica f una vez por valor distinto y devuelve lo mismo que entró: texto, lista o columna."""
    if x is None or isinstance(x, (str, int, float, np.integer, np.floating)):
        return f(x)
    if isinstance(x, pd.Series):
        if isinstance(x.dtype, pd.CategoricalDtype):
            x = x.astype(object)
        u = x.unique()
        m = {v: f(v) for v in u if not vacio(v)}
        return pd.Series([m.get(v) for v in x.array], index=x.index, name=x.name, dtype=object)
    x = list(x)
    m = {}
    return [m[v] if v in m else m.setdefault(v, f(v)) for v in x]


def rellenar(v, largo):
    """Una clave como texto y con sus ceros. None si no es una clave."""
    if vacio(v):
        return None
    if isinstance(v, (float, np.floating)):
        if v != int(v):
            return None
        v = int(v)
    v = re.sub(r"^(\d+)\.0+$", r"\1", str(v).strip())
    return v.zfill(largo) if v.isdigit() and len(v) <= largo else None


def distancia(a, b, tope):
    """Distancia de edición (Levenshtein); deja de contar al pasar el tope."""
    if abs(len(a) - len(b)) > tope:
        return tope + 1
    ant = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        act = [i]
        for j, y in enumerate(b, 1):
            act.append(min(ant[j] + 1, act[-1] + 1, ant[j - 1] + (x != y)))
        if min(act) > tope:
            return tope + 1
        ant = act
    return ant[-1]


def parecido(x, opciones, tolerancia):
    """Posición de la única opción más parecida, si se parece bastante."""
    if not x:
        return None
    lim = max(1, int(tolerancia * len(x)))
    d = [distancia(x, o, lim) for o in opciones]
    m = min(d) if d else lim + 1
    return d.index(m) if m <= lim and d.count(m) == 1 else None


# --- Datos incluidos -----------------------------------------------------------------

@lru_cache(maxsize=None)
def leer_json(paquete, nombre):
    ruta = Path(__file__).parent.parent / paquete / "datos" / f"{nombre}.json.gz"
    with gzip.open(ruta, "rt", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def _tabla(paquete, nombre):
    d = leer_json(paquete, nombre)
    if d.get("type") == "FeatureCollection":
        necesita("geopandas")
        import geopandas as gpd
        return gpd.GeoDataFrame.from_features(d["features"], crs=4326)
    return pd.DataFrame(d)


def tabla(paquete, nombre):
    """Una copia, para que nadie cambie los datos del paquete sin querer."""
    return _tabla(paquete, nombre).copy()


def ver(paquete, nombre):
    """Sin copiar: sólo para leer."""
    return _tabla(paquete, nombre)


def datos_del_paquete(paquete, nombres):
    """Para que paquete.nombre cargue la tabla la primera vez que se usa."""
    def al_pedir(n):
        if n in nombres:
            return tabla(paquete, n)
        raise AttributeError(f"{paquete} no tiene {n!r}")
    return al_pedir


def necesita(*paquetes):
    import importlib.util
    faltan = [p for p in paquetes if importlib.util.find_spec(p) is None]
    if faltan:
        alto(f"Para esto hace falta {y_lista(faltan)}.", f"Instálalo con: pip install {' '.join(faltan)}")


def exige_tabla(x, nombre="datos"):
    if not isinstance(x, pd.DataFrame):
        alto(f"{nombre} debe ser una tabla de pandas (DataFrame).")
