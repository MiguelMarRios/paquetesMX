"""Contexto municipal y por AGEB: población, vivienda, entorno urbano, servicios, traslados y marginación.

    import contextoMX as cx
    cx.obtener_contexto("Edomex", variables=["pct_viv_agua_entubada"])
    cx.mapa_rapido("pct_viv_agua_entubada", "Edomex")
"""
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

import territorioMX as tx
from territorioMX._comun import ErrorMx, alto, avisar, como_lista, datos_del_paquete, exige_tabla, leer_json, necesita, num, pl, ver, y_lista

from ._local import censo_local, mapa_local, opciones, poligonos_locales

__version__ = "0.5.3"
_DATOS = ["contexto_municipal", "contexto_municipal_2025", "contexto_ageb", "municipios_geo", "ageb_geo", "flujos_trabajo", "precision_2025"]
__getattr__ = datos_del_paquete("contextoMX", _DATOS)
__all__ = ["catalogo_variables", "obtener_contexto", "completar_contexto", "comparar_anios", "comparar_niveles", "obtener_flujos", "mapa_rapido", "mapa_flujos",
           "guardar_mapa", "guardar_para_creador", "censo_local", "poligonos_locales", "mapa_local", "opciones", "paletas", *_DATOS, "ErrorMx"]


def _v(n):
    return ver("contextoMX", n)


# --- Catálogo ----------------------------------------------------------------------------

def _anio(anio, nivel="municipio"):
    if anio not in (2020, 2025):
        alto("anio debe ser 2020 o 2025.", "2020 usa el Censo; 2025, la Encuesta Intercensal.")
    if nivel not in ("municipio", "ageb"):
        alto("nivel debe ser municipio o ageb.")
    if anio == 2025 and nivel == "ageb":
        alto("La Encuesta Intercensal 2025 no tiene resultados por AGEB.", 'Usa nivel="municipio" o anio=2020.')


def _cat(nivel="municipio", anio=2020):
    return pd.DataFrame(leer_json("contextoMX", "cat_ageb" if nivel == "ageb" else "cat_2025" if anio == 2025 else "cat_mun"))


def catalogo_variables(tema=None, nivel="municipio", anio=2020):
    """Qué variables hay, en qué unidad, de qué fuente y cómo se calcularon."""
    _anio(anio, nivel)
    c = _cat(nivel, anio)
    if tema is not None:
        malos = [t for t in como_lista(tema) if t not in set(c["tema"])]
        if malos:
            alto(f"No hay temas llamados {y_lista(malos)} en el nivel {nivel} de {anio}.", f"Los temas son: {y_lista(c['tema'])}.")
        c = c[c["tema"].isin(como_lista(tema))]
    return c.reset_index(drop=True)


def _tabla(nivel, anio=2020):
    return _v("contexto_ageb" if nivel == "ageb" else "contexto_municipal_2025" if anio == 2025 else "contexto_municipal")


def _poligonos(nivel, anio=2020):
    if nivel == "ageb":
        return _v("ageb_geo")
    g = _v("municipios_geo")
    if anio == 2025:
        # Los de 2025 son los de 2020 con los límites que cambiaron
        n = _v("geo_2025")
        g = pd.concat([g[~g["cvegeo"].isin(n["cvegeo"])], n]).sort_values("cvegeo")
    return g


def _elegir(temas, variables, nivel="municipio", anio=2020):
    c = catalogo_variables(temas, nivel, anio)
    if variables is not None:
        variables = como_lista(variables)
        malas = [v for v in variables if v not in set(_cat(nivel, anio)["variable"])]
        if malas:
            alto(f"No conozco estas variables en el nivel {nivel} de {anio}: {y_lista(malas)}.", f"Consulta catalogo_variables(nivel={nivel!r}, anio={anio}).")
        c = c[c["variable"].isin(variables)]
    return c


def _estados(estado, nivel):
    e = como_lista(estado)
    k = tx.as_cve_ent(e)
    if None in k:
        alto(f"No reconozco estos estados: {y_lista(x for x, c in zip(e, k) if c is None)}.")
    fuera = set(k) - set(_tabla(nivel)["cve_ent"])
    if fuera:
        alto(f"El nivel AGEB todavía no tiene datos de {y_lista(tx.as_nombre_estado(sorted(fuera)))}.", "Por ahora cubre la Ciudad de México y el Estado de México. A nivel municipal está todo el país.")
    return k


def obtener_contexto(estado=None, temas=None, variables=None, geometria=False, nivel="municipio", anio=2020, mensajes=True):
    """Una tabla con un renglón por municipio (o AGEB). geometria=True agrega los polígonos."""
    _anio(anio, nivel)
    d = _tabla(nivel, anio)
    if estado is not None:
        d = d[d["cve_ent"].isin(_estados(estado, nivel))]
    c = _elegir(temas, variables, nivel, anio)
    ids = ["cvegeo", "cve_ent", "nombre_estado", "cve_mun", "cvegeo_mun", "nombre_municipio"] if nivel == "ageb" else ["cve_ent", "nombre_estado", "cve_mun", "cvegeo", "nombre_municipio"]
    d = d[ids + list(c["variable"])].reset_index(drop=True)
    if mensajes:
        n, ne, nv = len(d), d["cve_ent"].nunique(), len(c)
        avisar(True, "✔", f"{num(n)} {pl(n, 'AGEB urbana', 'AGEB urbanas') if nivel == 'ageb' else pl(n, 'municipio', 'municipios')} de {ne} {pl(ne, 'estado', 'estados')} y {nv} {pl(nv, 'variable', 'variables')}.")
        if anio == 2025:
            p = _v("precision_2025")
            baja = int(((p["cv"] > 30) & p["cvegeo"].isin(d["cvegeo"]) & p["variable"].isin(c["variable"])).sum())
            if baja:
                avisar(True, "!", f"{num(baja)} {pl(baja, 'estimación tiene', 'estimaciones tienen')} precisión baja (coeficiente de variación mayor a 30 %). Míralas en precision_2025.")
        avisar(True, "ℹ", "Fuentes y método de cada variable en catalogo_variables().")
    if geometria:
        g = _poligonos(nivel, anio)
        sin = int((~d["cvegeo"].isin(g["cvegeo"])).sum())
        if sin:
            avisar(mensajes, "!", f"{sin} AGEB de 2020 no {pl(sin, 'tiene', 'tienen')} polígono en el Marco Geoestadístico 2025 y no se {pl(sin, 'dibuja', 'dibujan')}.")
        d = g.merge(d, on="cvegeo").sort_values("cvegeo").reset_index(drop=True)
        d = d[[k for k in d.columns if k != "geometry"] + ["geometry"]]
    return d


def completar_contexto(datos, municipio=None, estado=None, clave=None, temas=None, variables=None, anio=2020, mensajes=True):
    """Agrega variables de contexto a tu tabla, aunque los nombres de municipio vengan mal escritos."""
    _anio(anio)
    d = tx.completar_territorio(datos, municipio, estado, clave, mensajes=mensajes)
    if "cvegeo" not in d.columns:
        alto("Para unir el contexto necesito municipios, no sólo estados.")
    c = _elegir(temas, variables, anio=anio)
    rep = [v for v in c["variable"] if v in d.columns]
    if rep:
        alto(f"Tus datos ya tienen columnas con estos nombres: {y_lista(rep)}.", "Cámbiales el nombre o elige otras variables.")
    x = _tabla("municipio", anio).set_index("cvegeo")[list(c["variable"])].reindex(d["cvegeo"])
    x.index = d.index
    out = pd.concat([d, x], axis=1)
    out.attrs = dict(d.attrs)
    avisar(mensajes, "✔", f"Agregué {len(c)} {pl(len(c), 'variable', 'variables')} de contexto.")
    return out


# --- Comparar ------------------------------------------------------------------------------

_COMPARABLES = ["pct_mujeres", "pct_60_y_mas", "escolaridad_promedio", "pct_sin_servicios_salud", "pct_discapacidad", "pct_lengua_indigena", "ocupantes_por_vivienda",
                "pct_viv_agua_entubada", "pct_viv_drenaje", "pct_viv_internet", "pct_viv_computadora", "pct_viv_auto"]


def comparar_anios(variable, estado=None, confianza=0.90, mensajes=True):
    """Cuánto cambió cada municipio entre 2020 y 2025, y si el cambio rebasa el error de muestreo."""
    from statistics import NormalDist
    if variable not in _COMPARABLES:
        alto("variable debe ser una de las que se miden igual en 2020 y 2025.", f"Son: {y_lista(_COMPARABLES)}.")
    if not 0 < confianza < 1:
        alto("confianza debe estar entre 0 y 1.")
    a, d = _v("contexto_municipal").set_index("cvegeo")[variable], _v("contexto_municipal_2025")
    if estado is not None:
        d = d[d["cve_ent"].isin(_estados(estado, "municipio"))]
    cm = ver("territorioMX", "cambios_municipales")
    mov = d["cvegeo"].isin(set(cm["cvegeo_nuevo"]) | set(cm["cvegeo_origen"]))
    d = d[~mov & d[variable].notna()]
    p = _v("precision_2025")
    cv = p[p["variable"] == variable].set_index("cvegeo")["cv"]
    y0, y1 = d["cvegeo"].map(a), d[variable]
    ee = y1 * d["cvegeo"].map(cv) / 100 * NormalDist().inv_cdf(1 - (1 - confianza) / 2)
    r = d[["cve_ent", "nombre_estado", "cvegeo", "nombre_municipio"]].assign(y2020=y0, y2025=y1, cambio=(y1 - y0).round(2), li=(y1 - y0 - ee).round(2), ls=(y1 - y0 + ee).round(2))
    r["significativo"] = (r["li"] > 0) | (r["ls"] < 0)
    r = r.sort_values("cambio", ascending=False, kind="stable").reset_index(drop=True)
    if mensajes:
        s, z = int((r["significativo"] & (r["cambio"] > 0)).sum()), int((r["significativo"] & (r["cambio"] < 0)).sum())
        avisar(True, "✔", f"De {num(len(r))} {pl(len(r), 'municipio', 'municipios')}, {num(s)} {pl(s, 'sube', 'suben')}, {num(z)} {pl(z, 'baja', 'bajan')} y en {num(len(r) - s - z)} el cambio cabe en el error de muestreo (confianza de {round(100 * confianza)} %).")
        if mov.any():
            avisar(True, "ℹ", f"Dejé fuera {mov.sum()} {pl(mov.sum(), 'municipio que cambió', 'municipios que cambiaron')} de territorio después de 2020.")
    return r


def comparar_niveles(formula, estado=("CDMX", "Edomex"), ponderar=True, mensajes=True):
    """El mismo modelo por municipio y por AGEB, para ver si el resultado depende de la unidad de análisis.

    formula: "pct_viv_internet ~ escolaridad_promedio + densidad"
    """
    y, _, der = formula.partition("~")
    vars_ = [y.strip()] + [x.strip() for x in der.split("+") if x.strip()]
    if not y.strip() or len(vars_) < 2:
        alto('Escribe la fórmula así: "y ~ x1 + x2".')
    ag = set(_cat("ageb")["variable"])
    comunes = [v for v in _cat()["variable"] if v in ag]
    fuera = [v for v in vars_ if v not in comunes]
    if fuera:
        alto(f"Estas variables no existen en los dos niveles: {y_lista(fuera)}.", f"Variables comunes: {y_lista(comunes)}.")

    def ajusta(nivel):
        d = obtener_contexto(estado, variables=list(dict.fromkeys(vars_ + ["poblacion"])), nivel=nivel, mensajes=False)
        d = d[d[vars_].notna().all(axis=1) & (d["poblacion"] > 0)]
        z = (d[vars_] - d[vars_].mean()) / d[vars_].std()
        w = d["poblacion"].to_numpy(float) if ponderar else np.ones(len(d))
        X, Y = np.column_stack([np.ones(len(d)), z[vars_[1:]]]), z[vars_[0]].to_numpy()
        r = np.sqrt(w)
        be = np.linalg.lstsq(X * r[:, None], Y * r, rcond=None)[0]
        return be[1:], 1 - (w * (Y - X @ be) ** 2).sum() / (w * (Y - np.average(Y, weights=w)) ** 2).sum(), len(d)
    (bm, rm, nm), (ba, ra, na) = ajusta("municipio"), ajusta("ageb")
    out = pd.DataFrame({"variable": vars_[1:], "beta_municipio": bm.round(3), "beta_ageb": ba.round(3)})
    out["diferencia"] = (out["beta_ageb"] - out["beta_municipio"]).round(3)
    out["mismo_signo"] = np.sign(out["beta_municipio"]) == np.sign(out["beta_ageb"])
    out.attrs["ajuste"] = {"municipio": {"unidades": nm, "r2": round(rm, 3)}, "ageb": {"unidades": na, "r2": round(ra, 3)}}
    if mensajes:
        avisar(True, "✔", f"Mismo modelo con {nm} municipios (R² = {rm:.2f}) y {num(na)} AGEB (R² = {ra:.2f}).")
        c = out.loc[~out["mismo_signo"], "variable"]
        if len(c):
            avisar(True, "!", f"Cambia de signo al cambiar de nivel: {y_lista(c)}. El resultado depende de la unidad de análisis.")
        else:
            avisar(True, "ℹ", "Ningún efecto cambia de signo. Revisa la columna diferencia para ver cuánto cambia su tamaño.")
        avisar(True, "ℹ", "Una correlación entre áreas no dice nada de las personas: cuidado con la falacia ecológica.")
    return out


# --- Flujos --------------------------------------------------------------------------------

def _lugar(f, lugar, lado):
    if lugar is None:
        return f
    m = np.zeros(len(f), bool)
    for l in map(str, como_lista(lugar)):
        e = tx.as_cve_ent(l)
        if e:
            m |= (f[lado].str[:2] == e).to_numpy(bool)
            continue
        k = tx.as_cvegeo(l)
        if k is None:
            alto(f"No reconozco {l!r} como estado ni como municipio.", "Si el nombre se repite en varios estados, usa la clave de cinco dígitos.")
        m |= (f[lado] == k).to_numpy(bool)
    return f[m]


def obtener_flujos(origen=None, destino=None, minimo=100, mensajes=True):
    """Quién va a trabajar de un municipio a otro (Censo 2020, cuestionario ampliado)."""
    f = _v("flujos_trabajo")
    f = _lugar(_lugar(f[f["personas"] >= minimo], origen, "origen"), destino, "destino").reset_index(drop=True)
    if mensajes:
        avisar(True, "✔", f"{num(len(f))} {pl(len(f), 'flujo', 'flujos')} con {num(f['personas'].sum())} personas que trabajan fuera de su municipio.")
        avisar(True, "ℹ", "Estimaciones de la muestra del Censo 2020: con menos de 30 casos, tómalas con cuidado.")
        avisar(True, "ℹ", "No incluye a quien no dijo su municipio de trabajo (variable pct_destino_no_especificado).")
    return f


# --- Mapas ---------------------------------------------------------------------------------

paletas = {"agua": ["#EAF3F6", "#B7D7E3", "#6FAFC6", "#2E7FA0", "#11506B"], "verde": ["#F1F4E6", "#CFDDA9", "#9DBB6B", "#5F8F3A", "#2F5A1E"],
           "calor": ["#FBEFD9", "#F5C98B", "#E8904E", "#C4502C", "#7D2318"], "olivo": ["#F3F0E4", "#D9D3B5", "#A9AE7C", "#6E7A47", "#3B4527"]}
formatos = {"cuadrado": (1080, 1080), "retrato": (1080, 1350), "historia": (1080, 1920), "horizontal": (1600, 900)}
_FONDO, _TINTA = "#FBFAF6", "#23281B"


def _rampa(colores, n):
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    m = LinearSegmentedColormap.from_list("p", colores)
    return [to_hex(m(i / max(n - 1, 1))) for i in range(n)]


def _figura(formato):
    necesita("matplotlib", "geopandas")
    import matplotlib.pyplot as plt
    if formato not in formatos:
        alto(f"formato debe ser {y_lista(formatos)}.")
    an, al = (v / 150 for v in formatos[formato])
    fig = plt.figure(figsize=(an, al), dpi=150, facecolor=_FONDO)
    plt.close(fig)
    return fig, an, al


def _textos(fig, an, al, titulo, subtitulo, pie):
    """Título, subtítulo y pie dentro del margen; devuelve el espacio que queda para el mapa."""
    car = lambda tam: max(10, int((an - .7) * 72 / (tam * .5)))
    y = 1 - .28 / al
    for t, tam, peso, col in ((titulo, 17, "bold", _TINTA), (subtitulo, 10, "normal", "#4A4A4A")):
        if t:
            t = "\n".join(textwrap.wrap(t, int(car(tam) * (.93 if peso == "bold" else 1))))
            fig.text(.35 / an, y, t, size=tam, weight=peso, color=col, va="top", linespacing=1.15)
            y -= (t.count("\n") + 1) * tam * 1.3 / 72 / al + .06 / al
    pie = "\n".join(textwrap.wrap(pie, car(7.6)))
    fig.text(.35 / an, .22 / al, pie, size=7.6, color="#5A5A5A", va="bottom", linespacing=1.25)
    return (.22 + (pie.count("\n") + 1) * 7.6 * 1.3 / 72 + .1) / al, y - .05 / al


def mapa_rapido(variable, estado=None, titulo=None, subtitulo=None, paleta="calor", firma=None, clases=5, nivel="municipio", anio=2020, formato="cuadrado"):
    """Un mapa listo para publicar. Devuelve una figura de matplotlib; guárdala con guardar_mapa()."""
    _anio(anio, nivel)
    c = _cat(nivel, anio)
    if variable not in set(c["variable"]):
        alto(f"No conozco la variable {variable!r}.", f"Mira catalogo_variables(nivel={nivel!r}, anio={anio}).")
    info = c[c["variable"] == variable].iloc[0]
    pal = paletas.get(paleta) if isinstance(paleta, str) else paleta
    if pal is None:
        alto(f"paleta debe ser {y_lista(paletas)}, o una lista de colores.")
    fig, an, al = _figura(formato)
    d = obtener_contexto(estado, variables=variable, geometria=True, nivel=nivel, anio=anio, mensajes=False).to_crs(6372)
    v, gris = d[variable].copy(), "Sin dato"
    if anio == 2025:
        p = _v("precision_2025")
        baja = d["cvegeo"].isin(p.loc[(p["variable"] == variable) & (p["cv"] > 30), "cvegeo"])
        if baja.any():
            v[baja], gris = None, "Sin dato o poco precisa"
    if pd.api.types.is_numeric_dtype(v):
        br = np.unique(np.nanquantile(v.to_numpy(float), np.linspace(0, 1, clases + 1)))
        f = lambda x: f"{x:,.0f}" if np.abs(br).max() >= 100 else f"{x:,.1f}"
        niv = [f"{f(a)} a {f(z)}" for a, z in zip(br, br[1:])] or [f(br[0])]
        cod = np.where(v.isna(), -1, np.clip(np.searchsorted(br, v.to_numpy(float), side="left") - 1, 0, len(niv) - 1))
    else:
        niv = [x for x in ("Muy bajo", "Bajo", "Medio", "Alto", "Muy alto") if x in set(v)]
        cod = pd.Categorical(v, niv).codes
    col = _rampa(pal, len(niv))
    fuentes, cortas = leer_json("contextoMX", "fuentes"), leer_json("contextoMX", "fuentes_cortas")
    corta = cortas[next(k for k, f in fuentes.items() if f == info["fuente"])]
    y0, y1 = _textos(fig, an, al, titulo or info["descripcion"], subtitulo if subtitulo is not None else f"{info['descripcion']} ({info['unidad']}), {info['anio']}" if titulo else f"{info['unidad'][0].upper()}{info['unidad'][1:]}, {info['anio']}",
                     f"Fuente: {corta}." + (f"  {firma}" if firma else ""))
    from matplotlib.patches import Patch
    marcas = [Patch(color=k) for k in col] + ([Patch(color="#D0D0D0")] if (cod < 0).any() else [])
    ley = fig.legend(marcas, niv + ([gris] if (cod < 0).any() else []), loc="lower center", bbox_to_anchor=(.5, y0), ncols=3 if len(marcas) > 4 else len(marcas), frameon=False, fontsize=8.5,
                     title=info["unidad"][0].upper() + info["unidad"][1:], title_fontsize=8.5, handlelength=1.4, columnspacing=1.4)
    alto_ley = (.3 + .2 * int(np.ceil(len(marcas) / 3)) if len(marcas) > 4 else .5) / al
    ax = fig.add_axes([.35 / an, y0 + alto_ley + .1 / al, 1 - .7 / an, y1 - y0 - alto_ley - .1 / al])
    d.plot(ax=ax, color=[col[i] if i >= 0 else "#D0D0D0" for i in cod], edgecolor="none" if len(d) > 600 else "white", linewidth=.35)
    ax.set_axis_off()
    ley.set_zorder(5)
    return fig


def mapa_flujos(flujos, n=50, estado=None, titulo=None, subtitulo=None, firma=None, formato="cuadrado"):
    """Los flujos más grandes entre municipios, como arcos."""
    if not {"origen", "destino", "personas"} <= set(flujos.columns):
        alto("flujos debe venir de obtener_flujos().")
    if flujos.empty:
        alto("No hay flujos que dibujar.")
    fig, an, al = _figura(formato)
    f = flujos.sort_values("personas", ascending=False, kind="stable").head(n)
    g = _v("municipios_geo")
    ents = set(f["origen"].str[:2]) | set(f["destino"].str[:2]) if estado is None else set(_estados(estado, "municipio"))
    usa = g[g["cvegeo"].str[:2].isin(ents) | g["cvegeo"].isin(f["origen"]) | g["cvegeo"].isin(f["destino"])].to_crs(6372)
    pt = usa.set_index("cvegeo").geometry.representative_point()
    xy = lambda k: np.column_stack([pt.loc[k].x, pt.loc[k].y])
    o, d = xy(list(f["origen"])), xy(list(f["destino"]))
    todo = np.vstack([o, d])
    pad = max(*(todo.max(0) - todo.min(0)), 2e4) * .25
    t = np.linspace(0, 1, 40)[:, None]
    y0, y1 = _textos(fig, an, al, titulo or "Quién va a trabajar a dónde", subtitulo if subtitulo is not None else f"Los {len(f)} flujos más grandes entre municipios: {num(f['personas'].sum())} personas",
                     "Fuente: INEGI, Censo 2020, cuestionario ampliado (estimaciones ponderadas). Los puntos son los destinos." + (f"  {firma}" if firma else ""))
    ax = fig.add_axes([.35 / an, y0 + .55 / al, 1 - .7 / an, y1 - y0 - .55 / al])
    usa[usa["cvegeo"].str[:2].isin(ents)].plot(ax=ax, color="#ECE8DC", edgecolor="white", linewidth=.5)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    p = f["personas"].to_numpy(float)
    mapa, norma = LinearSegmentedColormap.from_list("c", paletas["calor"][1:]), Normalize(p.min(), p.max() if p.max() > p.min() else p.min() + 1)
    for i in np.argsort(p):
        a, z = o[i], d[i]
        m = (a + z) / 2 + np.array([-(z[1] - a[1]), z[0] - a[0]]) * .18
        c = (1 - t) ** 2 * a + 2 * (1 - t) * t * m + t**2 * z
        ax.plot(c[:, 0], c[:, 1], color=mapa(norma(p[i])), lw=.6 + 5 * norma(p[i]), alpha=.8, solid_capstyle="round")
    des = f.groupby("destino")["personas"].sum()
    q = xy(list(des.index))
    ax.scatter(q[:, 0], q[:, 1], s=12 + 130 * des / des.max(), color="#7D2318", edgecolor="white", linewidth=.8, zorder=5)
    ax.set_xlim(todo[:, 0].min() - pad, todo[:, 0].max() + pad)
    ax.set_ylim(todo[:, 1].min() - pad, todo[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()
    cb = fig.colorbar(ScalarMappable(norma, mapa), cax=fig.add_axes([.3, y0 + .32 / al, .4, .09 / al]), orientation="horizontal", format=lambda x, _: f"{x:,.0f}")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0)
    cb.ax.set_title("Personas", size=8.5, pad=4)
    return fig


def guardar_mapa(mapa, archivo, puntos=300):
    """Guarda la figura en PNG, TIFF, PDF o SVG, a 300 puntos por pulgada. Con puntos=150 pesa menos y mide lo de una red social."""
    mapa.savefig(archivo, dpi=puntos, facecolor=mapa.get_facecolor())
    avisar(True, "✔", f"Guardé {archivo}.")
    return archivo


def guardar_para_creador(datos, archivo, mensajes=True):
    """Guarda tu tabla o tu capa en el formato que abre el creador de mapas."""
    exige_tabla(datos)
    if datos.empty:
        alto("La tabla no tiene filas.")
    geo = hasattr(datos, "geometry") and hasattr(datos, "to_crs")
    archivo = Path(re.sub(r"[.](csv|geojson|json)$", "", str(archivo), flags=re.I) + (".geojson" if geo else ".csv"))
    d = datos.copy()
    # Las claves numéricas pierden el cero de los estados 01 a 09
    if "cvegeo" in d.columns and d["cvegeo"].dropna().astype(str).str.replace(r"\.0$", "", regex=True).str.len().max() <= 5:
        d["cvegeo"] = tx.formatear_cvegeo(d["cvegeo"], mensajes)
    if "cve_ent" in d.columns:
        k = tx.as_cve_ent(d["cve_ent"])
        d["cve_ent"] = k.where(k.notna(), d["cve_ent"].astype(object))
    if geo:
        if d.crs is None:
            alto("La capa no tiene sistema de coordenadas.", "Asígnalo con .set_crs().")
        archivo.write_text(d.to_crs(4326).to_json(drop_id=True), encoding="utf-8")
        como = "con su geometría"
    else:
        d.to_csv(archivo, index=False, encoding="utf-8")
        como = "se une por municipio" if "cvegeo" in d.columns else "se une por estado" if "cve_ent" in d.columns else "el creador te preguntará qué columnas usar"
    avisar(mensajes, "✔", f"Guardé {num(len(d))} filas en {archivo}: {como}.")
    avisar(mensajes, "ℹ", "Ábrelo en el creador de mapas con Abrir archivo, o arrástralo al mapa.")
    return archivo
