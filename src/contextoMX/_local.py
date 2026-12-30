"""El Censo 2020 por AGEB y manzana urbana, sus polígonos y su mapa."""
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import territorioMX as tx
from territorioMX._comun import alto, avisar, como_lista, exige_tabla, necesita, num, pl, y_lista

opciones = {"carpeta": None}
# variable, numerador, denominador (vacío: el dato tal cual), descripción
_DEF = [
    ("pct_viv_internet", "VPH_INTER", "TVIVPARHAB", "Viviendas con internet"),
    ("pct_viv_computadora", "VPH_PC", "TVIVPARHAB", "Viviendas con computadora, laptop o tablet"),
    ("pct_viv_celular", "VPH_CEL", "TVIVPARHAB", "Viviendas con teléfono celular"),
    ("pct_viv_telefono_fijo", "VPH_TELEF", "TVIVPARHAB", "Viviendas con línea telefónica fija"),
    ("pct_viv_television", "VPH_TV", "TVIVPARHAB", "Viviendas con televisor"),
    ("pct_viv_tv_paga", "VPH_STVP", "TVIVPARHAB", "Viviendas con televisión de paga"),
    ("pct_viv_refrigerador", "VPH_REFRI", "TVIVPARHAB", "Viviendas con refrigerador"),
    ("pct_viv_lavadora", "VPH_LAVAD", "TVIVPARHAB", "Viviendas con lavadora"),
    ("pct_viv_microondas", "VPH_HMICRO", "TVIVPARHAB", "Viviendas con horno de microondas"),
    ("pct_viv_auto", "VPH_AUTOM", "TVIVPARHAB", "Viviendas con automóvil o camioneta"),
    ("pct_viv_moto", "VPH_MOTO", "TVIVPARHAB", "Viviendas con motocicleta"),
    ("pct_viv_bicicleta", "VPH_BICI", "TVIVPARHAB", "Viviendas con bicicleta como transporte"),
    ("pct_viv_agua_entubada", "VPH_AGUADV", "TVIVPARHAB", "Viviendas con agua entubada en la vivienda o en el terreno"),
    ("pct_viv_agua_red", "VPH_AEASP", "TVIVPARHAB", "Viviendas con agua entubada del servicio público"),
    ("pct_viv_tinaco", "VPH_TINACO", "TVIVPARHAB", "Viviendas con tinaco"),
    ("pct_viv_cisterna", "VPH_CISTER", "TVIVPARHAB", "Viviendas con cisterna o aljibe"),
    ("pct_viv_drenaje", "VPH_DRENAJ", "TVIVPARHAB", "Viviendas con drenaje"),
    ("pct_viv_piso_tierra", "VPH_PISOTI", "TVIVPARHAB", "Viviendas con piso de tierra"),
    ("pct_viv_un_dormitorio", "VPH_1DOR", "TVIVPARHAB", "Viviendas con un solo dormitorio"),
    ("pct_viv_un_cuarto", "VPH_1CUART", "TVIVPARHAB", "Viviendas de un solo cuarto"),
    ("ocupantes_por_vivienda", "PROM_OCUP", "", "Ocupantes por vivienda, en promedio"),
    ("pct_viv_deshabitadas", "VIVPAR_DES", "VIVTOT", "Viviendas particulares deshabitadas"),
    ("pct_hogares_jefa", "HOGJEF_F", "TOTHOG", "Hogares con jefa"),
    ("pct_mujeres", "POBFEM", "POBTOT", "Mujeres"),
    ("pct_0_a_14", "POB0_14", "POBTOT", "Personas de 0 a 14 años"),
    ("pct_18_a_24", "P_18A24", "POBTOT", "Personas de 18 a 24 años"),
    ("pct_60_y_mas", "P_60YMAS", "POBTOT", "Personas de 60 años o más"),
    ("escolaridad_promedio", "GRAPROES", "", "Escolaridad promedio de las personas de 15 años o más"),
    ("pct_sin_servicios_salud", "PSINDER", "POBTOT", "Personas sin afiliación a servicios de salud"),
    ("pct_lengua_indigena", "P3YM_HLI", "P_3YMAS", "Personas de 3 años o más que hablan una lengua indígena"),
    ("pct_discapacidad", "PCON_DISC", "POBTOT", "Personas con discapacidad"),
    ("pct_ocupada", "POCUPADA", "P_12YMAS", "Personas ocupadas, entre las de 12 años o más"),
    ("pct_nacida_otra_entidad", "PNACOE", "POBTOT", "Personas nacidas en otra entidad"),
]
_OCULTO = 1.3  # el INEGI pone * cuando el conteo es de 1 o 2: su valor medio en las AGEB que sí cierran


def carpeta_local():
    """Dónde se guardan las descargas. Cámbiala con contextoMX.opciones["carpeta"] = "ruta"."""
    c = opciones["carpeta"] or os.environ.get("CONTEXTOMX_CARPETA")
    if c is None:
        base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
        if base is None:
            base = Path.home() / ("Library/Caches" if (Path.home() / "Library/Caches").exists() else ".cache")
        c = Path(base) / "contextoMX"
    Path(c).mkdir(parents=True, exist_ok=True)
    return Path(c)


def _bajar(url, destino, inicio):
    sirve = lambda f: f.exists() and f.stat().st_size > 50 and open(f, "rb").read(len(inicio)) == inicio
    if sirve(destino):
        return destino
    parcial = destino.with_name(destino.name + ".parcial")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (contextoMX, paquete de Python)"}), timeout=600) as r, open(parcial, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    except OSError:
        parcial.unlink(missing_ok=True)
        return None
    if not sirve(parcial):
        parcial.unlink(missing_ok=True)
        return None
    parcial.replace(destino)
    return destino


def _preparar(archivo):
    with zipfile.ZipFile(archivo) as z:
        f = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(f) as g:
            cab = [re.sub(r"[^A-Z0-9_]", "", c) for c in g.readline().decode("latin-1").split(",")]
        cab[0] = "ENTIDAD" if cab[0].endswith("ENTIDAD") else cab[0]
        uso = ["ENTIDAD", "MUN", "LOC", "AGEB", "MZA", "POBTOT", "TVIVPARHAB", *(d[1] for d in _DEF), *(d[2] for d in _DEF if d[2])]
        falta = [u for u in uso if u not in cab]
        if falta:
            alto(f"El archivo del INEGI cambió: no trae {y_lista(falta)}.")
        with z.open(f) as g:
            # Unos estados vienen en UTF-8 y otros en Latin-1; aquí sólo se usan claves y números
            d = pd.read_csv(g, header=None, names=cab, skiprows=1, usecols=list(dict.fromkeys(uso)), dtype=str, encoding="latin-1", keep_default_na=False)
    for c, n in (("ENTIDAD", 2), ("MUN", 3), ("LOC", 4), ("AGEB", 4), ("MZA", 3)):
        d[c] = d[c].str.strip().str.zfill(n)
    d = d[d["AGEB"] != "0000"].reset_index(drop=True)
    n = lambda v: pd.to_numeric(d[v].where(d[v] != "*", str(_OCULTO)), errors="coerce").to_numpy(float)
    mza = (d["MZA"] != "000").to_numpy()
    viv = np.where(d["TVIVPARHAB"] == "*", np.nan, n("TVIVPARHAB"))
    k = d["ENTIDAD"] + d["MUN"] + d["LOC"] + d["AGEB"]
    o = {"cvegeo": k + d["MZA"].where(mza, ""), "cve_ent": d["ENTIDAD"], "cvegeo_mun": k.str[:5], "cvegeo_ageb": k, "poblacion": n("POBTOT"), "viviendas": viv}
    for nombre, a, b, _ in _DEF:
        x = n(a)
        if b:
            q = viv if b == "TVIVPARHAB" else n(b)
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.where(q > 0, np.minimum(100 * x / q, 100), np.nan)
        o[nombre] = np.where(np.isnan(viv), np.nan, x)
    o = pd.DataFrame(o)
    return o[~mza].drop(columns="cvegeo_ageb").reset_index(drop=True), o[mza].reset_index(drop=True)


def _leer(ent, nivel):
    r = [carpeta_local() / f"censo_local_{ent}_{x}_v2.pkl" for x in ("ageb", "manzana")]
    if all(x.exists() for x in r):
        try:
            return pd.read_pickle(r[nivel == "manzana"])
        except Exception:
            pass  # la guardó otra versión de pandas: se vuelve a armar con el zip ya descargado
    nombre = f"resageburb_{ent}csv20.zip"
    z = carpeta_local() / nombre
    if not z.exists():
        print(f"ℹ Descargando el Censo por AGEB y manzana de {tx.as_nombre_estado([ent])[0]} (sólo la primera vez)...")
    url = f"https://www.inegi.org.mx/contenidos/programas/ccpv/iter/zip/resageburb20/{nombre}"
    z = _bajar(url, z, b"PK")
    if z is None:
        alto(f"No pude descargar {url}.", f"Revisa tu conexión o bájalo a mano y guárdalo en {carpeta_local()}.")
    tablas = _preparar(z)
    for x, t in zip(r, tablas):
        t.to_pickle(x)
    return tablas[nivel == "manzana"]


def _lugares(estado, municipio):
    mun = None
    if municipio is not None:
        mun = []
        for m in map(str, como_lista(municipio)):
            if re.fullmatch(r"\d{4,5}", m):
                k = m.zfill(5)
            else:
                k = next((c for e in (como_lista(estado) if estado is not None else [None]) for c in tx.as_cvegeo([m], e) if isinstance(c, str)), None)
            if k is None:
                alto(f"No reconozco este municipio: {m}.", "Da también estado, o la clave de 5 dígitos.")
            mun.append(k)
    if mun is not None:
        ent = list(dict.fromkeys(k[:2] for k in mun))
    elif estado is None:
        ent = [f"{i:02d}" for i in range(1, 33)]
    else:
        e = como_lista(estado)
        ent = list(tx.as_cve_ent(e))
        mal = [a for a, b in zip(e, ent) if not isinstance(b, str)]
        if mal:
            alto(f"No reconozco estos estados: {y_lista(mal)}.")
    return ent, mun


def _nivel(nivel):
    if nivel not in ("ageb", "manzana"):
        alto('nivel debe ser "ageb" o "manzana".')


def censo_local(estado=None, municipio=None, nivel="ageb", mensajes=True):
    """33 variables del Censo 2020 por AGEB o manzana urbana, de cualquier estado o municipio.

    Se descargan la primera vez. El INEGI oculta los conteos de 1 o 2: aquí valen 1.3, y las manzanas con 1 o 2 viviendas
    se quedan sin dato. d.attrs["variables"] describe cada columna.
    """
    _nivel(nivel)
    ent, mun = _lugares(estado, municipio)
    d = pd.concat([_leer(e, nivel) for e in ent], ignore_index=True)
    if mun is not None:
        d = d[d["cvegeo_mun"].isin(mun)].reset_index(drop=True)
    if d.empty:
        alto("Ese municipio no tiene localidades urbanas en el Censo 2020: no hay AGEB ni manzanas publicadas.")
    d.attrs["variables"] = {a: x for a, _, _, x in _DEF}
    avisar(mensajes, "✔", f"Censo 2020: {num(len(d))} {'AGEB' if nivel == 'ageb' else 'manzanas'} urbanas con {num(d['poblacion'].sum())} habitantes.")
    if d["viviendas"].isna().any():
        avisar(mensajes, "ℹ", f"{num(d['viviendas'].isna().sum())} tienen 1 o 2 viviendas y se quedan sin dato, por confidencialidad del INEGI.")
    return d


def poligonos_locales(estado=None, municipio=None, nivel="ageb", mensajes=True):
    """Polígonos de AGEB o manzanas del Marco Geoestadístico. Para manzanas, pide sólo los municipios que necesitas."""
    _nivel(nivel)
    necesita("geopandas")
    import geopandas as gpd
    ent, mun = _lugares(estado, municipio)
    if mun is None:
        import contextoMX as cx
        c = cx.contexto_municipal
        mun = sorted(c.loc[c["cve_ent"].isin(ent), "cvegeo"])
    capa = "agebu" if nivel == "ageb" else "mza"
    r = [carpeta_local() / f"{capa}_{m}.json" for m in mun]
    falta = sum(not x.exists() for x in r)
    if falta:
        avisar(mensajes, "ℹ", f"Descargando polígonos de {num(falta)} {pl(falta, 'municipio', 'municipios')} (sólo la primera vez)...")
    g, sin = [], 0
    for m, x in zip(mun, r):
        if _bajar(f"https://gaia.inegi.org.mx/wscatgeo/v2/geo/{capa}/{m[:2]}/{m[2:]}", x, b"{") is None:
            sin += 1
            continue
        try:
            q = gpd.read_file(x)
        except Exception:
            continue
        if len(q) and "cvegeo" in q:
            if nivel == "manzana" and "ambito" in q:
                q = q[q["ambito"] == "Urbana"]
            g.append(q[["cvegeo", "geometry"]])
    if sin:
        avisar(mensajes, "!", f"{sin} {pl(sin, 'municipio no respondió', 'municipios no respondieron')}: sin localidades urbanas, o sin conexión con el INEGI.")
    if not g:
        alto("No encontré polígonos para ese lugar.")
    return pd.concat(g, ignore_index=True).drop_duplicates("cvegeo", ignore_index=True)


def mapa_local(datos, variable="estimacion", titulo=None, subtitulo=None, fuente=None, unidad=None, paleta="calor", clases=5, ocultar=True, formato="cuadrado"):
    """Mapa por AGEB o manzana de censo_local() o de encuestasMX.estimar_local(). Deja en gris lo marcado como "no publicar"."""
    necesita("geopandas", "matplotlib")
    from matplotlib.patches import Patch

    import contextoMX as cx
    exige_tabla(datos)
    if "cvegeo" not in datos or not datos["cvegeo"].astype(str).str.len().isin([13, 16]).all():
        alto("datos debe tener cvegeo de 13 caracteres (AGEB) o de 16 (manzana).")
    if variable not in datos:
        alto(f"No encontré la columna {variable}.")
    v = pd.to_numeric(datos[variable], errors="coerce").astype(float)
    gris = "Sin dato"
    if ocultar and "uso" in datos and (datos["uso"] == "no publicar").any():
        v, gris = v.where(datos["uso"] != "no publicar"), "Sin dato o poco confiable"
    if v.isna().all():
        alto("Ninguna área tiene una estimación confiable para dibujar.", "Con ocultar=False se dibujan todas, para explorar.")
    pal = cx.paletas.get(paleta) if isinstance(paleta, str) else paleta
    if pal is None:
        alto(f"paleta debe ser {y_lista(cx.paletas)}, o una lista de colores.")
    g = poligonos_locales(municipio=list(dict.fromkeys(datos["cvegeo"].str[:5])), nivel="ageb" if len(datos["cvegeo"].iloc[0]) == 13 else "manzana").to_crs(6372)
    x = g["cvegeo"].map(dict(zip(datos["cvegeo"], v))).to_numpy(float)
    br = np.unique(np.nanquantile(x, np.linspace(0, 1, clases + 1)))
    f = lambda q: f"{q:,.0f}" if np.abs(br).max() > 100 else f"{q:,.1f}"
    niv = [f"{f(a)} a {f(z)}" for a, z in zip(br, br[1:])] or [f(br[0])]
    cod = np.where(np.isnan(x), -1, np.clip(np.searchsorted(br, x, side="left") - 1, 0, len(niv) - 1))
    col = cx._rampa(pal, len(niv))
    des = datos.attrs.get("variables", {}).get(variable)
    unidad = unidad or ("%" if variable.startswith("pct_") or (variable == "estimacion" and datos.attrs.get("porcentaje")) else "")
    fuente = fuente or ("INEGI, Censo 2020" if des else None)
    fig, an, al = cx._figura(formato)
    y0, y1 = cx._textos(fig, an, al, titulo or des or "", subtitulo or "", f"Fuente: {fuente}." if fuente else "")
    hay = (cod < 0).any()
    marcas = [Patch(color=k) for k in col] + ([Patch(color="#D9D6CC")] if hay else [])
    fig.legend(marcas, niv + ([gris] if hay else []), loc="lower center", bbox_to_anchor=(.5, y0), ncols=3 if len(marcas) > 4 else len(marcas), frameon=False, fontsize=8.5, title=unidad, title_fontsize=8.5, handlelength=1.4, columnspacing=1.4)
    ley = (.3 + .2 * int(np.ceil(len(marcas) / 3)) if len(marcas) > 4 else .5) / al
    ax = fig.add_axes([.35 / an, y0 + ley + .1 / al, 1 - .7 / an, y1 - y0 - ley - .1 / al])
    g.plot(ax=ax, color=[col[i] if i >= 0 else "#D9D6CC" for i in cod], edgecolor="white", linewidth=.1 if len(g) > 1500 else .3)
    ax.set_axis_off()
    return fig
