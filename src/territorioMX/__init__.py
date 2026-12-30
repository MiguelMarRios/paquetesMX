"""Nombres y claves de estados y municipios de México.

    import territorioMX as tx
    tx.limpiar_municipios(["cuautitlan izcalli", "Ecatepec"], estado="edomex")
"""
import re
from functools import lru_cache

import pandas as pd

from ._comun import (ErrorMx, alto, avisar, cada_uno, como_lista, datos_del_paquete, exige_tabla, leer_json, lista_citada,
                     normalizar, parecido, pl, rellenar, sin_acentos, vacio, ver, y_lista)

__version__ = "0.5.3"
__all__ = ["limpiar_estados", "limpiar_municipios", "validar_estados", "validar_municipios", "completar_territorio", "as_cve_ent",
           "as_cvegeo", "as_nombre_estado", "as_nombre_municipio", "es_cve_ent", "es_cvegeo", "formatear_cve_ent", "formatear_cvegeo",
           "a_municipios_2020", "nombres_estados", "nombres_municipios", "ubicar_municipios", "estados", "municipios", "cambios_municipales", "ErrorMx"]

__getattr__ = datos_del_paquete("territorioMX", ["estados", "municipios", "cambios_municipales"])


def _edo():
    return ver("territorioMX", "estados")


def _mun():
    return ver("territorioMX", "municipios")


# --- Claves ----------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _validas(largo):
    return frozenset(_edo()["cve_ent"] if largo == 2 else _mun()["cvegeo"])


def _clave(x, largo, que, mensajes):
    def f(v):
        k = rellenar(v, largo)
        return k if k in _validas(largo) else None
    r = cada_uno(x, f)
    if mensajes:
        malas = [a for a, b in zip(como_lista(x), como_lista(r)) if b is None and not vacio(a)]
        if malas:
            n = len(malas)
            avisar(True, "!", f"{n} {pl(n, 'clave', 'claves')} de {que} no {pl(n, 'existe', 'existen')} en el catálogo y {pl(n, 'quedó vacía', 'quedaron vacías')}: {lista_citada(malas)}")
    return r


def formatear_cve_ent(x, mensajes=True):
    """Clave de estado con dos dígitos: 9 -> '09'."""
    return _clave(x, 2, "estado", mensajes)


def formatear_cvegeo(x, mensajes=True):
    """Clave de municipio con cinco dígitos: 9015 -> '09015'."""
    return _clave(x, 5, "municipio", mensajes)


def es_cve_ent(x):
    """¿Es una clave de estado que existe?"""
    return cada_uno(x, lambda v: rellenar(v, 2) in _validas(2))


def es_cvegeo(x):
    """¿Es una clave de municipio que existe?"""
    return cada_uno(x, lambda v: rellenar(v, 5) in _validas(5))


# --- Estados ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _indice_estados():
    e = _edo()
    t = {}
    for col in ("nombre_estado", "nombre_oficial", "abreviatura", "sigla"):
        for n, k in zip(e[col], e["cve_ent"]):
            t.setdefault(normalizar(n), k)
    for n, k in leer_json("territorioMX", "alias_estados").items():
        t.setdefault(n, k)
    return t, dict(zip(e["nombre_estado"], e["cve_ent"]))


@lru_cache(maxsize=None)
def _estado(v):
    """(clave, cómo se encontró)"""
    if vacio(v):
        return None, None
    t, exactos = _indice_estados()
    s = str(v)
    if s in exactos:
        return exactos[s], "correcto"
    if re.fullmatch(r"\s*\d{1,2}(\.0+)?\s*", s):
        k = rellenar(v, 2)
        return (k, "clave") if k in _validas(2) else (None, None)
    n = normalizar(s)
    if n in t:
        return t[n], "texto"
    j = parecido(n, list(t), 0.25)
    if j is None:
        # Dos escrituras del mismo estado pueden empatar
        return None, None
    return list(t.values())[j], "aproximado"


_FORMATOS = {"nombre": "nombre_estado", "oficial": "nombre_oficial", "clave": "cve_ent", "abreviatura": "abreviatura", "sigla": "sigla"}


@lru_cache(maxsize=None)
def _columna_estado(formato):
    e = _edo()
    return dict(zip(e["cve_ent"], e[_FORMATOS[formato]]))


def limpiar_estados(x, formato="nombre", mensajes=True):
    """Corrige nombres de estados. formato: nombre, oficial, clave, abreviatura o sigla."""
    if formato not in _FORMATOS:
        alto(f"formato debe ser {y_lista(_FORMATOS)}.")
    col, nom = _columna_estado(formato), _columna_estado("nombre")
    if mensajes:
        _contar({v: _estado(v) for v in como_lista(x) if not vacio(v)}, nom, "estado")
    return cada_uno(x, lambda v: col.get(_estado(v)[0]))


def _contar(r, nom, que, ambiguos=(), sin_estado=False):
    limpio = lambda v: v if isinstance(v, str) or not isinstance(v, tuple) else v[0]
    cambio = [v for v, (k, p) in r.items() if p not in (None, "correcto")]
    aprox = [v for v, (k, p) in r.items() if p == "aproximado"]
    falta = [v for v, (k, p) in r.items() if k is None and v not in ambiguos]
    avisar(True, "ℹ", f"Revisando {len(r)} {que}{pl(len(r), ' distinto', 's distintos')}.")
    if cambio:
        avisar(True, "✔", f"{pl(len(cambio), 'Se corrigió', 'Se corrigieron')} {len(cambio)}: {lista_citada(f'{limpio(v)} → {nom.get(r[v][0])}' for v in cambio)}")
    if aprox:
        avisar(True, "!", f"{len(aprox)} se {pl(len(aprox), 'encontró', 'encontraron')} por parecido de escritura. {pl(len(aprox), 'Revísalo', 'Revísalos')}.")
    if ambiguos:
        n = len(ambiguos)
        avisar(True, "✖", f"{n} {pl(n, 'nombre existe', 'nombres existen')} en más de un estado: {lista_citada(map(limpio, ambiguos))}. Indica estado=.")
    if falta:
        avisar(True, "✖", f"{pl(len(falta), 'No se reconoció', 'No se reconocieron')} {len(falta)}: {lista_citada(map(limpio, falta))}")
        if sin_estado:
            avisar(True, "ℹ", "Con estado= también se buscan errores de escritura.")
    if not (cambio or falta or ambiguos):
        avisar(True, "✔", f"Todos los {que}s ya estaban bien escritos.")


# --- Municipios ------------------------------------------------------------------------

_VACIAS = {"de", "del", "la", "las", "los", "el", "y", "municipio", "alcaldia", "delegacion", "heroica", "h", "villa", "san", "santa", "santo"}


def _esqueleto(x):
    return " ".join(p for p in normalizar(x).split() if p not in _VACIAS)


@lru_cache(maxsize=None)
def _indice_municipios(ent):
    m = _mun()
    if ent:
        m = m[m["cve_ent"] == ent]
    k = list(m["cvegeo"])
    formas = {"correcto": list(m["nombre_municipio"]), "texto": [normalizar(n) for n in m["nombre_municipio"]],
              "esqueleto": [_esqueleto(n) for n in m["nombre_municipio"]]}
    ind = {}
    for f, l in formas.items():
        d = {}
        for n, c in zip(l, k):
            d.setdefault(n, []).append(c)
        ind[f] = d
    return k, formas, ind


@lru_cache(maxsize=None)
def _municipio(v, estado=None):
    """(clave, cómo se encontró, si es ambiguo)"""
    if vacio(v):
        return None, None, False
    ent = _estado(estado)[0]
    s = str(v)
    if re.fullmatch(r"\s*\d{4,5}(\.0+)?\s*", s):
        k = rellenar(v, 5)
        ok = k in _validas(5) and (ent is None or k[:2] == ent)
        return (k, "clave", False) if ok else (None, None, False)
    claves, formas, ind = _indice_municipios(ent)
    busca = {"correcto": s, "texto": normalizar(s), "esqueleto": _esqueleto(s)}
    for f in ("correcto", "texto", "esqueleto"):
        h = ind[f].get(busca[f], [])
        if len(h) == 1:
            return h[0], f, False
        if len(h) > 1:
            return None, None, True
    h = [c for c, t in zip(claves, formas["texto"]) if t.startswith(busca["texto"] + " ")]
    if len(h) == 1:
        return h[0], "inicio", False
    if len(h) > 1:
        return None, None, True
    if ent:
        j = parecido(busca["texto"], formas["texto"], 0.2)
        if j is not None:
            return claves[j], "aproximado", False
    return None, None, False


def _pares(x, estado):
    x_l = como_lista(x)
    e = [None] * len(x_l) if estado is None else como_lista(estado)
    if len(e) == 1:
        e = e * len(x_l)
    if len(e) != len(x_l):
        alto("estado debe ser uno solo, o tener el mismo largo que x.")
    return x_l, [None if vacio(v) else v for v in e]


def _devolver(x, r):
    if isinstance(x, pd.Series):
        return pd.Series(r, index=x.index, name=x.name, dtype=object)
    return r if not (x is None or isinstance(x, (str, int, float))) else r[0]


@lru_cache(maxsize=None)
def _nombres_mun():
    return dict(zip(_mun()["cvegeo"], _mun()["nombre_municipio"]))


def limpiar_municipios(x, estado=None, formato="nombre", mensajes=True):
    """Corrige nombres de municipios, o da su clave con formato='clave'. Con estado= reconoce más."""
    if formato not in ("nombre", "clave"):
        alto("formato debe ser nombre o clave.")
    xs, es = _pares(x, estado)
    nom = _nombres_mun()
    res = [_municipio(v, e) for v, e in zip(xs, es)]
    if mensajes:
        r, amb = {}, []
        for v, e, z in zip(xs, es, res):
            if vacio(v):
                continue
            r[(v, e)] = z[:2]
            if z[2] and (v, e) not in amb:
                amb.append((v, e))
        _contar(r, nom, "municipio", amb, estado is None)
    return _devolver(x, [nom.get(z[0]) if formato == "nombre" else z[0] for z in res])


# --- Validar ---------------------------------------------------------------------------

def _validar(x, correctos, limpio, que, funcion, mensajes):
    xs = como_lista(x)
    bien = [not vacio(v) and str(v) in correctos for v in xs]
    if mensajes:
        u = {str(v): l for v, l in zip(xs, limpio) if not vacio(v)}
        mal = [v for v in u if v not in correctos]
        if not mal:
            avisar(True, "✔", f"Los {len(u)} {que}s distintos están bien escritos." if len(u) != 1 else f"El {que} está bien escrito.")
        else:
            avisar(True, "!", f"{len(mal)} {que}{pl(len(mal), ' no coincide', 's no coinciden')} con el catálogo: {lista_citada(mal)}")
            for t, f in (("En mayúsculas", lambda v: v.isupper()), ("En minúsculas", lambda v: v.islower()),
                         ("Sin acentos o sin eñe", lambda v: u[v] is not None and u[v] != v and sin_acentos(u[v]) == v), ("No se reconocen", lambda v: u[v] is None)):
                s = [v for v in mal if f(v)]
                if s:
                    avisar(True, "  •", f"{t}: {lista_citada(s)}")
            avisar(True, "ℹ", f"Usa {funcion}() para corregirlos.")
    return pd.Series(bien, index=x.index) if isinstance(x, pd.Series) else bien


def validar_estados(x, mensajes=True):
    """Dice cuáles nombres de estado están escritos como en el catálogo."""
    n = _columna_estado("nombre")
    return _validar(x, set(n.values()), [n.get(_estado(v)[0]) for v in como_lista(x)], "estado", "limpiar_estados", mensajes)


def validar_municipios(x, estado=None, mensajes=True):
    """Dice cuáles nombres de municipio están escritos como en el catálogo."""
    n = _nombres_mun()
    xs, es = _pares(x, estado)
    return _validar(x, set(n.values()), [n.get(_municipio(v, e)[0]) for v, e in zip(xs, es)], "municipio", "limpiar_municipios", mensajes)


# --- Conversiones cortas ---------------------------------------------------------------

def as_cve_ent(x):
    """Clave de estado a partir de cualquier escritura."""
    return limpiar_estados(x, "clave", mensajes=False)


def as_nombre_estado(x):
    return limpiar_estados(x, "nombre", mensajes=False)


def as_cvegeo(x, estado=None):
    """Clave de municipio a partir de su nombre."""
    return limpiar_municipios(x, estado, "clave", mensajes=False)


def as_nombre_municipio(x, estado=None):
    return limpiar_municipios(x, estado, "nombre", mensajes=False)


def nombres_estados():
    return list(_edo()["nombre_estado"])


def nombres_municipios(estado=None):
    """Nombres de los municipios de uno o varios estados."""
    m = _mun()
    if estado is None:
        return list(m["nombre_municipio"])
    e = como_lista(as_cve_ent(como_lista(estado)))
    if None in e:
        alto(f"No se reconoce el estado {como_lista(estado)[e.index(None)]}.")
    return list(m.loc[m["cve_ent"].isin(e), "nombre_municipio"])


def ubicar_municipios(x):
    """En qué estado está cada municipio, cuando el nombre es único."""
    n = _columna_estado("nombre")
    return cada_uno(as_cvegeo(x), lambda k: None if k is None else n[k[:2]])


def a_municipios_2020(x, mensajes=True):
    """Cambia las claves de municipios creados después de 2020 por las del municipio del que salieron."""
    cm = ver("territorioMX", "cambios_municipales")
    primero = cm.drop_duplicates("cvegeo_nuevo")
    m = dict(zip(primero["cvegeo_nuevo"], primero["cvegeo_origen"]))
    xs = [rellenar(v, 5) for v in como_lista(x)]
    cambia = [v for v in xs if v in m]
    if cambia:
        n, k = len(cambia), len(set(cambia))
        avisar(mensajes, "✔", f"Reemplacé {n} {pl(n, 'clave', 'claves')} de {k} {pl(k, 'municipio creado', 'municipios creados')} después de 2020.")
        dobles = [v for v in cm.loc[cm["cvegeo_nuevo"].duplicated(), "cvegeo_nuevo"] if v in cambia]
        if dobles:
            nom = dict(zip(cm["cvegeo_nuevo"], cm["nombre_nuevo"]))
            avisar(mensajes, "!", f"{lista_citada(nom[d] for d in dobles)} salió de más de un municipio: lo asigné al primero de cambios_municipales.")
    return _devolver(x, [m.get(v, v) for v in xs])


# --- Completar una tabla -----------------------------------------------------------------

_CANDIDATAS = {"cvegeo": ["cvegeo", "cve_geo", "clave_municipio", "cve_municipio", "clave_mun"],
               "municipio": ["nombre_municipio", "municipio", "nom_mun", "alcaldia", "mun"],
               "estado": ["nombre_estado", "estado", "entidad", "nom_ent", "cve_ent", "entidad_federativa", "ent"]}


def _columna(data, dada, tipo):
    if dada is not None:
        if dada not in data.columns:
            alto(f"La columna {dada} no está en la tabla.")
        return dada
    m = {sin_acentos(str(c)).lower(): c for c in reversed(data.columns)}
    return next((m[c] for c in _CANDIDATAS[tipo] if c in m), None)


def completar_territorio(data, municipio=None, estado=None, clave=None, poblacion=False, mensajes=True):
    """Agrega claves y nombres correctos de estado y municipio a una tabla."""
    exige_tabla(data)
    cc, cm, ce = _columna(data, clave, "cvegeo"), _columna(data, municipio, "municipio"), _columna(data, estado, "estado")
    if cc is None and cm is None and ce is None:
        alto("No encontré columnas de municipio, estado ni clave.", "Indícalas con municipio=, estado= o clave=.")
    extra = ["poblacion"] if poblacion else []
    if cc is not None or cm is not None:
        if cc is not None:
            avisar(mensajes, "ℹ", f"Usando la clave de la columna {cc}.")
            k = formatear_cvegeo(data[cc], mensajes)
        else:
            avisar(mensajes, "ℹ", f"Usando la columna {cm}{'' if ce is None else f' y el estado de {ce}'}.")
            k = limpiar_municipios(data[cm], None if ce is None else data[ce], "clave", mensajes)
        cols, base, llave = ["cve_ent", "nombre_estado", "cve_mun", "cvegeo", "nombre_municipio"] + extra, _mun(), "cvegeo"
    else:
        avisar(mensajes, "ℹ", f"La tabla sólo trae estados: uso la columna {ce}.")
        k = limpiar_estados(data[ce], "clave", mensajes)
        cols, base, llave = ["cve_ent", "nombre_estado"] + extra, _edo(), "cve_ent"
    nuevo = base.set_index(llave, drop=False)[cols].reindex(list(k))
    nuevo.index = data.index
    out = pd.concat([nuevo, data.drop(columns=[c for c in cols if c in data.columns])], axis=1)
    out.attrs = dict(data.attrs)
    agregadas = [c for c in cols if c not in data.columns]
    if agregadas:
        avisar(mensajes, "✔", f"Columnas agregadas: {', '.join(agregadas)}.")
    return out
