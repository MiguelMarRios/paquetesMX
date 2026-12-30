"""Unir tablas, dejar columnas comunes y comparar ediciones."""
import re

import numpy as np
import pandas as pd
from scipy import stats

from territorioMX import es_cvegeo
from territorioMX._comun import alto, avisar, como_lista, lista_corta, num, pl, plano, y_lista

from . import _base as b
from ._codificar import exige_crudos
from ._diseno import avisar_faltantes, disenar, grupos_de, influencia

TAMANOS = ["Menos de 2,500", "2,500 a 14,999", "15,000 a 99,999", "100,000 y más"]
_MAPAS = {"enigh": dict(geo="ubica_geo", sexo="sexo_jefe", mujer=2, edad="edad_jefe", tam=["tam_loc"], mapa={1: 3, 2: 2, 3: 1, 4: 0}),
          "enoe": dict(ent=["cve_ent", "ent"], mun=["cve_mun", "mun"], sexo="sex", mujer=2, edad="eda", tam=["t_loc_tri", "t_loc"], mapa={1: 3, 2: 2, 3: 1, 4: 0}),
          "envipe": dict(geo="cvegeo", sexo="sexo", mujer=2, edad="edad"),
          "intercensal": dict(ent=["cve_ent"], mun=["cve_mun"], sexo="sexo", mujer=3, edad="edad", tam=["tamloc"], mapa={1: 0, 2: 1, 3: 2, 4: 2, 5: 3})}


def _dos(s, w):
    n = b.numeros(s)
    u = {v: None if v != v else str(int(v)).zfill(w) for v in np.unique(n)}
    return pd.Series([u.get(v) for v in n], index=s.index, dtype=object)


def _mapa_comun(datos, d):
    hay = lambda *v: next((x for x in v if x in datos.columns), None)
    m = dict(ent=["cve_ent", "ent", "entidad"], mun=["cve_mun", "mun"], sexo=hay("sexo", "sex"), mujer=2, edad=hay("edad", "edad_v", "eda"))
    tam = hay("tloc", "t_loc", "tam_loc")
    if tam and d:
        k = d["codigos"][d["codigos"]["variable"] == tam]
        r = {}
        for v, e in zip(k["valor"], k["etiqueta"]):
            t = plano(e)
            if re.search(r"^menor|menos de|hasta 2 ?,?499", t) and re.search(r"2 ?,?500|2 ?,?499", t):
                r[b.llave(v)] = 0
            elif re.search(r"2 ?,?500", t):
                r[b.llave(v)] = 1
            elif re.search(r"15 ?,?000|15 mil", t):
                r[b.llave(v)] = 2
            elif "100" in t:
                r[b.llave(v)] = 3
            elif not b.clase_especial(e):
                r = {}
                break
        if r:
            m.update(tam=[tam], mapa={int(z): q for z, q in r.items()})
    return m


def armonizar(datos, mensajes=True):
    """Agrega las mismas columnas en todas las encuestas: cve_ent, cvegeo, mujer, edad y tamano_localidad."""
    a = b.marca(datos)
    exige_crudos(datos, "armonizar")
    fam = b.registro_de(a, a["tabla"])["familia"]
    d = b.dic_de(datos, False)
    m = _MAPAS.get(fam) or _mapa_comun(datos, d)
    primera = lambda v: next((x for x in (v or []) if x in datos.columns), None)
    ent, mun, tam = primera(m.get("ent")), primera(m.get("mun")), primera(m.get("tam"))
    n = {}
    if m.get("geo") in datos.columns:
        g = b.clave_municipal(datos[m["geo"]])
        n["cve_ent"], n["cvegeo"] = g.str[:2], g
    elif ent:
        n["cve_ent"] = _dos(datos[ent], 2)
        if mun:
            n["cvegeo"] = n["cve_ent"] + _dos(datos[mun], 3)
    if m.get("sexo") in datos.columns:
        s = b.numeros(datos[m["sexo"]])
        n["mujer"] = pd.array(np.where(np.isnan(s), None, s == m["mujer"]), dtype="boolean")
    if m.get("edad") in datos.columns:
        e = b.numeros(datos[m["edad"]])
        e[(e == 999) | ((e == 99) & (fam in ("enoe", "envipe")))] = np.nan
        if d:
            k = d["codigos"][d["codigos"]["variable"] == m["edad"]]
            e[np.isin(e, [b.a_num(v) for v, t in zip(k["valor"], k["etiqueta"]) if b.clase_especial(t) == "no_sabe"])] = np.nan
        n["edad"] = e
    if tam:
        s = b.numeros(datos[tam])
        n["tamano_localidad"] = pd.Categorical.from_codes([m["mapa"].get(int(v), -1) if v == v else -1 for v in s], TAMANOS)
    else:
        n["tamano_localidad"] = pd.Categorical([None] * len(datos), TAMANOS)
    if "cvegeo" in n:
        n["cvegeo"] = n["cvegeo"].where(es_cvegeo(n["cvegeo"]).fillna(False).astype(bool), None)
    out = datos.assign(**n)
    out.attrs = dict(datos.attrs)
    avisar(mensajes, "✔", f"Agregué {y_lista(c for c in ('cve_ent', 'cvegeo', 'mujer', 'edad', 'tamano_localidad') if c in n)}.")
    return out


# --- Unir ----------------------------------------------------------------------------------

def unir_tablas(x, y, columnas=None, mensajes=True):
    """Pega las columnas de una tabla a otra de la misma encuesta (hogares a personas), con sus llaves y sin duplicar."""
    ax, ay = b.marca(x), b.marca(y)
    if (ax["encuesta"], ax["edicion"], ax.get("trimestre")) != (ay["encuesta"], ay["edicion"], ay.get("trimestre")):
        alto("Sólo se unen tablas de la misma encuesta y edición; para varias ediciones usa apilar_ediciones().")

    def prepara(d, a):
        # La misma persona se llama llavesde en una tabla y llavemod en otra
        v = next((c for c in ("llavemod", "llaveper") if c in d.columns), None)
        if v and "llavesde" not in d.columns:
            d = d.assign(llavesde=d[v])
        r = b.registro_de(a, a["tabla"])
        return d, r, ["llavesde" if k in ("llavemod", "llaveper") else k for k in b.llaves_de(r)]
    x, rx, kx = prepara(x, ax)
    y, ry, ky = prepara(y, ay)
    if len(ky) > len(kx):
        x, rx, kx, ax, y, ry, ky, ay = y, ry, ky, ay, x, rx, kx, ax
    llaves = [k for k in kx if k in ky]
    if ax["encuesta"] == "enoe":
        llaves += [c for c in ("tipo", "mes_cal") if c in x.columns and c in y.columns]
    faltan = [k for k in llaves if k not in x.columns or k not in y.columns]
    if faltan:
        alto(f"A alguna de las tablas le faltan las llaves {y_lista(faltan)}.")
    junta = lambda d: pd.Series(list(zip(*[b.llaves_columna(d[k]) for k in llaves])), index=d.index, dtype=object)
    kxv, kyv = junta(x), junta(y)
    rep = int(kyv.duplicated().sum())
    if rep:
        alto(f"La tabla {ay['tabla']!r} tiene {num(rep)} {pl(rep, 'llave repetida', 'llaves repetidas')}: unirla duplicaría registros.",
             "Una tabla con varios renglones por unidad (como ingresos) se resume antes de unirla.")
    traer = [c for c in y.columns if c not in x.columns] if columnas is None else [c for c in como_lista(columnas) if c not in llaves]
    noesta = [c for c in traer if c not in y.columns]
    if noesta:
        alto(f"La tabla {ay['tabla']!r} no tiene {y_lista(noesta)}.")
    pos = {k: i for i, k in enumerate(kyv)}
    i = np.array([pos.get(k, -1) for k in kxv])
    out = x.assign(**{c: y[c].reset_index(drop=True).reindex(i).set_axis(x.index) for c in traer})
    out.attrs = dict(x.attrs)
    if not rx["diseno"] and ry["diseno"]:
        out.attrs["encuestasMX"] = ax.con(diseno_de=ay["tabla"])
    if mensajes:
        sin, sobran = int((i < 0).sum()), len(set(pos) - set(kxv))
        avisar(True, "✔", f"Uní {len(traer)} {pl(len(traer), 'columna', 'columnas')} de {ay['tabla']} a {num(len(x))} registros de {ax['tabla']} con {y_lista(llaves)}.")
        if sin:
            avisar(True, "!", f"{num(sin)} {pl(sin, 'registro', 'registros')} de {ax['tabla']} no {pl(sin, 'encontró', 'encontraron')} pareja en {ay['tabla']}.")
        if sobran:
            avisar(True, "ℹ", f"{num(sobran)} {pl(sobran, 'unidad', 'unidades')} de {ay['tabla']} no {pl(sobran, 'tiene', 'tienen')} registros en {ax['tabla']}.")
    return out


# --- Ediciones -----------------------------------------------------------------------------

def _ola(a):
    pre = a["encuesta"].replace("enigh_", "") + " " if a["encuesta"] in ("enigh_nc", "enigh_tradicional") else ""
    return f"{pre}{a['edicion']}" + (f"-T{a['trimestre']}" if a.get("trimestre") else "")


def _tablas(t):
    if len(t) == 1 and isinstance(t[0], (list, tuple)):
        t = t[0]
    if len(t) < 2:
        alto("Necesito al menos dos tablas.")
    aa = [b.marca(x) for x in t]
    if len({b.registro_de(a)["familia"] for a in aa}) > 1:
        alto("Las tablas son de encuestas distintas.")
    if len({a["tabla"] for a in aa}) > 1:
        alto("Las tablas deben ser la misma tabla en distintas ediciones.")
    o = [_ola(a) for a in aa]
    if len(set(o)) < len(o):
        alto(f"Hay ediciones repetidas: {y_lista(x for x in o if o.count(x) > 1)}.")
    return list(t), aa, o


def revisar_variables(*tablas, variables=None, max_categorias=20):
    """Qué variables faltan en alguna edición y cuáles cambiaron de categorías."""
    t, _, olas = _tablas(tablas)
    todas = como_lista(variables) or list(dict.fromkeys(c for x in t for c in x.columns if not str(c).startswith("_")))
    f = []
    for v in todas:
        esta = [v in x.columns for x in t]
        tabs = []
        for x in t:
            if v in x.columns:
                n = x[v].astype(object).map(lambda z: str(z).strip(), na_action="ignore").value_counts()
                tabs.append(n)
        cambia = None
        if len(tabs) > 1 and all(len(n) <= max_categorias for n in tabs):
            # Cuenta como cambio si en una ola pesa al menos 0.5 % y en otra no aparece nunca
            cambia = any(set(p.index[p / p.sum() >= .005]) - set(q.index) for p in tabs for q in tabs)
        nota = f"Falta en {y_lista(o for o, s in zip(olas, esta) if not s)}" if not all(esta) else "Sus categorías cambian entre olas: revisa el cuestionario" if cambia else ""
        f.append([v, *esta, all(esta), cambia, nota])
    return pd.DataFrame(f, columns=["variable", *olas, "en_todas", "categorias_cambian", "nota"])


def _mismo_tipo(partes):
    """Un año leído como texto ("01") y otro como número (1) se apilarían como dos categorías distintas."""
    for c in partes[0].columns:
        num_ = [pd.api.types.is_numeric_dtype(p[c]) for p in partes]
        txt = [p[c].dropna() for p, n in zip(partes, num_) if not n]
        if not any(num_) or not any(len(t) for t in txt):
            continue
        u = {str(z).strip() for t in txt for z in t.unique()} - {""}
        if not u or not all(b.es_numero(z) for z in u):
            continue
        clave = all(z.isdigit() for z in u) and any(z.startswith("0") and len(z) > 1 for z in u) and len({len(z) for z in u}) == 1
        ancho = len(next(iter(u)))
        for p, n in zip(partes, num_):
            if clave and n:
                p[c] = pd.Series([None if z != z else str(int(z)).zfill(ancho) for z in p[c].to_numpy(float, na_value=np.nan)], index=p.index, dtype=object)
            elif not clave and not n:
                p[c] = b.numeros(p[c])


def apilar_ediciones(*tablas, variables=None, solo_comunes=False, cruzar_rupturas=False, mensajes=True):
    """Junta la misma tabla de varias ediciones y avisa qué falta, qué cambió y si hubo ruptura de serie."""
    t, aa, olas = _tablas(tablas)
    orden = sorted(range(len(t)), key=lambda i: aa[i]["edicion"] + (aa[i].get("trimestre") or 0) / 10)
    t, aa, olas = [t[i] for i in orden], [aa[i] for i in orden], [olas[i] for i in orden]
    regs = [b.registro_de(a) for a in aa]
    series = list(dict.fromkeys(r["serie"] for r in regs))
    if len(series) > 1 and not cruzar_rupturas:
        alto(f"Estas ediciones pertenecen a series distintas: {y_lista(series)}.", "El INEGI no las considera comparables. Si aun así quieres juntarlas, usa cruzar_rupturas=True.")
    base = regs[-1]
    dis = [base["upm"], base["estrato"], base["factor"]]
    renombres = []
    # fac y fac_tri en la ENOE son lo mismo: se queda el nombre de la edición más reciente
    for i, r in enumerate(regs):
        cambio = {v: n for v, n in zip((r["upm"], r["estrato"], r["factor"]), dis) if v and n and v != n and v in t[i].columns and n not in t[i].columns}
        if cambio:
            at = t[i].attrs
            t[i] = t[i].rename(columns=cambio)
            t[i].attrs = at
            renombres += [f"{v} → {n} ({olas[i]})" for v, n in cambio.items()]
    rev = revisar_variables(t, variables=variables)
    quedan = list(rev.loc[rev["en_todas"], "variable"]) if solo_comunes else list(rev["variable"])
    quedan = list(dict.fromkeys(quedan + [v for v in dis if v] + [k for r in regs for k in b.llaves_de(r)]))
    partes = []  # una por edición
    for x, o in zip(t, olas):
        p = pd.DataFrame({c: (x[c].astype(object) if isinstance(x[c].dtype, pd.CategoricalDtype) else x[c]) if c in x.columns else pd.Series([None] * len(x), index=x.index, dtype=object) for c in quedan})
        p["_edicion"] = o
        partes.append(p)
    _mismo_tipo(partes)
    out = pd.concat(partes, ignore_index=True).copy()
    trim = [a["edicion"] * 4 + (a.get("trimestre") or 0) for a in aa]
    # En la ENOE cada vivienda permanece cinco trimestres: sólo dentro de esa ventana comparten muestra
    panel = bool(base["panel"]) and max(trim) - min(trim) <= 4
    a = aa[-1].con(base=aa[-1], edicion=[z["edicion"] for z in aa], olas=olas, apilada=True, trimestre=None, encuestas=[z["encuesta"] for z in aa], panel_unido=panel)
    out.attrs["encuestasMX"] = a
    out.attrs["revision"] = b.Ligero({c: rev[c].astype(object).tolist() for c in rev})
    if mensajes:
        avisar(True, "✔", f"Junté {len(olas)} olas ({y_lista(olas)}): {num(len(out))} registros.")
        f = rev.loc[~rev["en_todas"] & rev["variable"].isin(quedan), "variable"]
        if len(f):
            avisar(True, "!", f"{len(f)} {pl(len(f), 'variable no está', 'variables no están')} en todas las olas y {pl(len(f), 'quedó', 'quedaron')} vacías donde faltan: {lista_corta(f)}.")
        if solo_comunes and not rev["en_todas"].all():
            avisar(True, "ℹ", f"Descarté {(~rev['en_todas']).sum()} variables que no están en todas las olas.")
        c = rev.loc[(rev["categorias_cambian"] == True) & rev["variable"].isin(quedan) & ~rev["variable"].isin(dis), "variable"]  # noqa: E712
        if len(c):
            avisar(True, "!", f"{len(c)} {pl(len(c), 'variable cambia', 'variables cambian')} de categorías entre olas: {lista_corta(c)}. Revisa el cuestionario de cada edición antes de compararlas (detalle en revisar_variables()).")
        if len(series) > 1:
            avisar(True, "!", "Cruzaste una ruptura de serie: las diferencias pueden deberse al cambio de método.")
        if renombres:
            avisar(True, "ℹ", f"Las variables del diseño cambiaron de nombre; las uní: {y_lista(renombres)}.")
        if base["panel"]:
            avisar(True, "ℹ", f"La {a['encuesta'].upper()} es de panel: las viviendas que se repiten entre olas se tratan como el mismo conglomerado." if panel
                   else "Las olas están a más de cinco trimestres: no comparten viviendas y se tratan como muestras independientes.")
    return out


def comparar_ediciones(datos, variable, ediciones=None, por=None, tipo="media", denominador=None, escala=None, deflactor=None, confianza=0.90, mensajes=True):
    """Cuánto cambió una cifra entre dos ediciones, con su intervalo y si el cambio es significativo.

    deflactor= multiplica la primera edición, para comparar pesos constantes.
    """
    a = b.marca(datos)
    if not a.get("apilada"):
        alto("Usa una tabla de apilar_ediciones().")
    ed = [str(e) for e in (ediciones or (a["olas"][0], a["olas"][-1]))]
    if len(ed) != 2 or any(e not in a["olas"] for e in ed):
        alto(f"Indica dos olas de: {y_lista(a['olas'])}.")
    tipo = "razon" if denominador else tipo
    por = como_lista(por)
    for v in [variable, *([denominador] if denominador else []), *por]:
        if v not in datos.columns:
            alto(f"No encontré la variable {v!r}.")
    x = datos[datos["_edicion"].isin(ed)]
    x.attrs = dict(datos.attrs)
    d = disenar(x, mensajes=False)
    x = d.datos
    y = b.a_numero(x[variable], variable)
    den = b.a_numero(x[denominador], denominador) if denominador else None
    ola = x["_edicion"].astype(object).to_numpy()
    sin = [e for e in ed if np.isnan(y[ola == e]).all()]
    if sin:
        alto(f"La variable {variable} no existe en {y_lista(sin)}.")
    if deflactor is not None:
        if not (np.isfinite(deflactor) and deflactor > 0):
            alto("deflactor debe ser un número positivo.")
        if tipo == "razon":
            avisar(True, "!", "El deflactor no se aplica a las razones: la ola inicial queda en sus propios precios.")
    if mensajes:
        avisar_faltantes(d, variable, denominador, por, "razon" if tipo == "total" else tipo)
    if deflactor is not None and tipo != "razon":
        y = np.where(ola == ed[0], y * deflactor, y)
    binaria = np.isin(y[~np.isnan(y)], (0, 1)).all()
    if escala is None:
        escala = 100 if tipo == "razon" or (tipo == "media" and binaria) else 1
    z = stats.norm.ppf(1 - (1 - confianza) / 2)
    f = []
    for g, m in grupos_de(x, d.dentro, por):
        e1, i1, u1 = influencia(d, y, den, m & (ola == ed[0]), tipo)
        e2, i2, u2 = influencia(d, y, den, m & (ola == ed[1]), tipo)
        V = d.varianza(np.column_stack([i1, i2]), u1 | u2)
        c, p = np.array([-1.0, 1.0]), np.array([-e2 / e1**2, 1 / e1]) if e1 else np.full(2, np.nan)
        se, sp = np.sqrt(max(c @ V @ c, 0)), np.sqrt(max(p @ V @ p, 0)) if e1 else np.nan
        # Un grupo que sólo existe en una ola, o sin variación, no se puede comparar
        if not u1.any() or not u2.any():
            f.append((*g, *[np.nan] * 9, None))
            continue
        if not se > 1e-9 * max(abs(e1), abs(e2)):
            se = sp = np.nan
        dif, pct = (e2 - e1) * escala, 100 * (e2 / e1 - 1) if e1 else np.nan
        li, ls = dif - z * se * escala, dif + z * se * escala
        f.append((*g, e1 * escala, e2 * escala, dif, se * escala, li, ls, pct, pct - 100 * z * sp, pct + 100 * z * sp, None if np.isnan(li) else bool(li > 0 or ls < 0)))
    out = pd.DataFrame(f, columns=[*por, f"est_{ed[0]}", f"est_{ed[1]}", "diferencia", "ee_diferencia", "li", "ls", "cambio_pct", "li_pct", "ls_pct", "significativa"])
    vacias = int(out["significativa"].isna().sum())
    if not vacias:
        out["significativa"] = out["significativa"].astype(bool)
    if mensajes:
        avisar(True, "✔", f"Cambio de {variable} entre {ed[0]} y {ed[1]}" + (f" en {len(out)} grupos" if por else "") + f", con intervalos al {round(100 * confianza)} %"
               + (f" y la ola inicial a precios de la final (×{deflactor:.6g})" if deflactor is not None else "") + ".")
        if vacias:
            avisar(True, "!", f"{vacias} {pl(vacias, 'comparación quedó vacía', 'comparaciones quedaron vacías')}: el grupo no existe en las dos olas o su error no se puede medir.")
        ns = int((out["significativa"] == False).sum())  # noqa: E712
        if ns:
            avisar(True, "ℹ", f"{ns} {pl(ns, 'diferencia no es estadísticamente significativa: no la', 'diferencias no son estadísticamente significativas: no las')} reportes como cambio.")
        r = datos.attrs.get("revision")
        if r and dict(zip(r["variable"], r["categorias_cambian"])).get(variable) is True:
            avisar(True, "!", f"Las categorías de {variable} cambian entre olas: la comparación puede no ser válida.")
    return out
