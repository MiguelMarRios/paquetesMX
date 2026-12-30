"""Descarga y lectura de los microdatos."""
import io
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from territorioMX._comun import alto, avisar, leer_json, num, y_lista

from . import _base as b

INEGI = "https://www.inegi.org.mx/contenidos/programas/"
opciones = {"carpeta": None}


def carpeta_cache(paquete="encuestasMX"):
    """Dónde se guardan las descargas. Cámbiala con encuestasMX.opciones['carpeta'] = 'ruta'."""
    c = opciones["carpeta"] or os.environ.get("ENCUESTASMX_CARPETA")
    if c is None:
        base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
        if base is None:
            base = Path.home() / ("Library/Caches" if (Path.home() / "Library/Caches").exists() else ".cache")
        c = Path(base) / paquete
    Path(c).mkdir(parents=True, exist_ok=True)
    return Path(c)


def descargar(url, nombre=None):
    destino = carpeta_cache() / (nombre or url.split("/")[-1])
    # El INEGI contesta con una página web cuando el archivo no está: se comprueba que sea un zip
    if destino.exists() and zipfile.is_zipfile(destino):
        return destino
    print(f"ℹ Descargando {destino.name} del INEGI (sólo la primera vez)...")
    parcial = destino.with_name(destino.name + ".parcial")
    try:
        pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (encuestasMX, paquete de Python)"})
        with urllib.request.urlopen(pedido, timeout=600) as r, open(parcial, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if not zipfile.is_zipfile(parcial):
            raise OSError("no es un zip")
    except OSError as e:
        parcial.unlink(missing_ok=True)
        alto(f"No pude descargar {url} ({e}).", "Bájalo a mano y pásalo en archivo=.")
    parcial.replace(destino)
    return destino


def _reparar(v):
    """El archivo se lee byte por byte; aquí se decide si cada celda venía en UTF-8 o en Latin-1."""
    if not isinstance(v, str):
        return ""
    if not v.isascii():
        crudo = v.encode("latin-1", "replace")
        try:
            v = crudo.decode("utf-8")
        except UnicodeDecodeError:
            v = crudo.decode("cp1252", "replace")
    return v.strip(" \t\r\n")


def leer_csv(archivo, columnas=None):
    crudo = Path(archivo).read_bytes() if not isinstance(archivo, bytes) else archivo
    if b"\n" not in crudo[:2_000_000]:
        # Algunos archivos del INEGI separan los renglones sólo con \r
        crudo = crudo.replace(b"\r", b"\n")
    linea = crudo[:200_000].split(b"\n", 1)[0].decode("latin-1")
    sep = max(",;\t|", key=linea.count)
    op = dict(dtype=str, keep_default_na=False, na_filter=False, encoding="latin-1", sep=sep, index_col=False, skip_blank_lines=True)
    try:
        d = pd.read_csv(io.BytesIO(crudo), lineterminator="\n", **op)
    except pd.errors.ParserError:
        d = pd.read_csv(io.BytesIO(crudo), engine="python", on_bad_lines="skip", **op)
    d.columns = [_reparar(str(c)).replace("\ufeff", "").replace('"', "").strip() for c in d.columns]
    nuevas = {}
    for i, c in enumerate(d.columns):
        s = d.iloc[:, i]
        cod, u = pd.factorize(s)
        limpio = [_reparar(v) for v in u]
        if any(x != y for x, y in zip(u, limpio)) or (cod < 0).any():
            s = pd.Series(np.array(limpio + [""], dtype=object)[cod], index=d.index, dtype=d.iloc[:, i].dtype)
        nuevas[i] = s
    out = pd.concat(nuevas, axis=1)
    out.columns = d.columns
    return out


def leer_dbf(crudo):
    """Tablas DBF, sin más paquetes: ENIGH y ENOE se publican así."""
    n, cab, largo = int.from_bytes(crudo[4:8], "little"), int.from_bytes(crudo[8:10], "little"), int.from_bytes(crudo[10:12], "little")
    campos, p = [("_borrado", "C", 1)], 32
    while crudo[p] != 13 and p < cab:
        c = crudo[p:p + 32]
        campos.append((c[:11].split(b"\0")[0].decode("latin-1").strip().lower(), chr(c[11]), c[16]))
        p += 32
    tipo = np.dtype({"names": [f"f{i}" for i in range(len(campos))], "formats": [f"S{c[2]}" for c in campos], "itemsize": largo})
    n = min(n, (len(crudo) - cab) // largo)
    m = np.frombuffer(crudo, tipo, n, cab)
    m = m[m["f0"] != b"*"]
    d = {}
    for i, (nombre, t, _) in enumerate(campos[1:], 1):
        cod, u = pd.factorize(m[f"f{i}"])
        texto = [_reparar(x.decode("latin-1").replace("\0", "")) for x in u]
        v = np.array([b.a_num(x) for x in texto]) if t in "NF" else np.array(texto, dtype=object)
        d[nombre] = v[cod] if len(v) else np.array([], dtype=object)
    return pd.DataFrame(d)


def _del_zip(archivo, elegir, que):
    """Los bytes de la única tabla que cumple."""
    with zipfile.ZipFile(archivo) as z:
        dentro = [i for i in z.infolist() if not i.is_dir()]
        f = [i for i in dentro if elegir(i.filename.replace("\\", "/"))]
        if not f:
            alto(f"El zip no trae {que}.", f"Trae: {y_lista([Path(i.filename).name for i in dentro][:15])}.")
        return z.read(f[0]), f[0].filename


def _leer_dentro(archivo, elegir, que):
    crudo, nombre = _del_zip(archivo, elegir, que)
    return leer_dbf(crudo) if nombre.lower().endswith(".dbf") else leer_csv(crudo)


def _nombre(ruta):
    return Path(ruta).stem.lower()


def _leer_archivo(archivo, tabla):
    p = Path(archivo)
    if not p.exists():
        alto(f"No existe {archivo}.")
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            exacto = any(_nombre(n) == tabla and n.lower().endswith((".csv", ".dbf")) for n in z.namelist())
        return _leer_dentro(p, lambda n: n.lower().endswith((".csv", ".dbf")) and (_nombre(n) == tabla if exacto else tabla in _nombre(n)), f"la tabla {tabla!r}")
    if p.suffix.lower() == ".dbf":
        return leer_dbf(p.read_bytes())
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return leer_csv(p)


def _abiertos(reg, trimestre, archivo):
    a = pd.DataFrame(leer_json("encuestasMX", "registro_abiertos"))
    a = a[(a["encuesta"] == reg["encuesta"]) & (a["edicion"] == reg["edicion"]) & (a["tabla"] == reg["tabla"])]
    if trimestre:
        a = a[a["trimestre"].isna() | (a["trimestre"] == str(trimestre))]
    a = a.iloc[0]
    archivo = Path(archivo) if archivo is not None else descargar(INEGI + a["url"])
    if not archivo.exists():
        alto(f"No existe {archivo}.")
    if archivo.suffix.lower() != ".zip":
        return leer_csv(archivo)
    quiero = a["archivo"].split("/")[-1]
    return _leer_dentro(archivo, lambda n: n.split("/")[-1] == quiero and not re.search("dicci|catalogo", n.rpartition("/")[0], re.I), quiero)


def _enigh(encuesta, edicion, tabla):
    prog = {"enigh": "enigh_ns"}.get(encuesta, encuesta)
    f = next(x for x in leer_json("encuestasMX", "enlaces")["enigh"] if (x["programa"], x["year"], x["tabla"]) == (prog, edicion, tabla))
    # Las ediciones viejas repiten nombres de archivo: se guardan con el año
    zip_ = descargar(f["url"], f"{encuesta}_{edicion}_{tabla}.zip")
    return _leer_dentro(zip_, lambda n: n.lower().endswith("." + f["formato"]) and re.search(f["patron"], _nombre(n)), f"la tabla {tabla!r}")


def _enoe(edicion, trimestre, tabla):
    f = next((x["url"] for x in leer_json("encuestasMX", "enlaces")["enoe"] if (x["year"], x["trimestre"]) == (edicion, trimestre)),
             f"{INEGI}enoe/15ymas/microdatos/enoe_{edicion}_trim{trimestre}_dbf.zip")
    return _leer_dentro(descargar(f, f"enoe_{edicion}_{trimestre}.zip"), lambda n: re.search(rf"^([a-z]+_)?{tabla}[tn]?\d*\.dbf$", n.split("/")[-1], re.I), f"la tabla {tabla!r}")


def _intercensal(estado, tabla):
    from territorioMX import as_cve_ent
    k = "00" if estado is None else as_cve_ent(estado)
    if k is None:
        alto(f"No reconozco el estado {estado!r}.")
    url = next(x["url"] for x in leer_json("encuestasMX", "enlaces")["intercensal"] if x["clave"] == k)
    if k == "00":
        avisar(True, "!", "Son más de 700 MB y millones de registros. Con estado= bajas uno solo.")
    raiz = {"personas": "persona", "viviendas": "vivienda"}[tabla]
    return _leer_dentro(descargar(url), lambda n: n.lower().endswith(".csv") and raiz in _nombre(n) and not re.search("dicci|catalog|metadat", n, re.I), f"la tabla {tabla!r}")


def leer_encuesta(encuesta, edicion, tabla, trimestre=None, estado=None, archivo=None, codificar=False, mensajes=True):
    """Descarga (una vez) y lee una tabla de una encuesta del INEGI o de la ENSANUT.

    codificar=True cambia los códigos por sus respuestas. Mira qué hay con resumen_encuestas()
    y encuestas_disponibles("endutih").
    """
    encuesta, tabla, edicion = encuesta.lower(), tabla.lower(), int(edicion)
    if encuesta in ("enoe", "ensu") and trimestre is None:
        alto(f"Para la {encuesta.upper()} indica el trimestre (1 a 4).")
    reg = b.buscar_registro(encuesta, edicion, tabla, trimestre)
    if reg["lectura"] == "ensanutMX" and archivo is None:
        import ensanutMX
        return ensanutMX.leer_ensanut(edicion, tabla, codificar=codificar, mensajes=mensajes)
    if reg["lectura"] == "abiertos":
        d = _abiertos(reg, trimestre, archivo)
    elif archivo is not None:
        d = _leer_archivo(archivo, tabla)
    elif encuesta.startswith("enigh"):
        d = _enigh(encuesta, edicion, tabla)
    elif encuesta == "enoe":
        d = _enoe(edicion, trimestre, tabla)
    elif encuesta == "intercensal":
        d = _intercensal(estado, tabla)
    else:
        d = _leer_archivo(descargar(f"{INEGI}envipe/{edicion}/microdatos/bd_envipe_{edicion}_csv.zip"), tabla)
    d.columns = [str(c).lower() for c in d.columns]
    b.revisar_diseno(d, reg)
    d.attrs["encuestasMX"] = b.Ligero(encuesta=encuesta, edicion=edicion, tabla=tabla, trimestre=trimestre)
    if mensajes:
        avisar(True, "✔", f"Leí {b.etiqueta_encuesta(b.marca(d))}, tabla {tabla}: {num(len(d))} registros de {reg['unidad']}.")
        if not reg["validada"]:
            avisar(True, "ℹ", "Las cifras oficiales de esta edición todavía no están verificadas en las pruebas del paquete.")
        if not codificar and b.dic_de(d, False) is not None:
            avisar(True, "ℹ", "Son los códigos originales. revisar_datos() busca errores y codificar() pone las respuestas.")
    if codificar:
        from ._codificar import codificar as poner
        d = poner(d, mensajes=mensajes)
    return d
