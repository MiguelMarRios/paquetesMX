"""De tus análisis a Word, en formato de artículo: tablas numeradas y editables, figuras a 300 dpi o más y mapas con cuadrícula.

    import paperMX as pp
    t = pp.tabla_modelos({"Modelo 1": m1, "Modelo 2": m2}, titulo="Factores asociados")
    pp.en_word(t, pp.figura(fig, "Título de la figura"), archivo="resultados.docx")

Para una revista en inglés: pp.idioma("en")
"""
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from territorioMX._comun import ErrorMx, alto, avisar, necesita, y_lista

__version__ = "0.5.1"
__all__ = ["idioma", "tabla_descriptivos", "tabla_modelos", "tabla_sem", "tabla_correlaciones", "tabla_estimaciones", "tabla_libre", "Tabla", "figura",
           "guardar_figura", "con_cuadricula", "en_word", "en_excel", "ErrorMx"]

_LEN = {"i": 0}
_T = {
    "tabla": ("Tabla", "Table"), "figura": ("Figura", "Figure"), "nota": ("Nota.", "Note."), "variable": ("Variable", "Variable"), "media": ("Media", "Mean"),
    "mediap": ("Media o %", "Mean or %"), "de": ("DE", "SD"), "min": ("Mín.", "Min."), "max": ("Máx.", "Max."), "faltan": ("Sin dato", "Missing"), "total": ("Total", "Total"),
    "ref": ("ref.", "ref."), "const": ("Constante", "Intercept"), "obs": ("Observaciones", "Observations"), "r2": ("R²", "R²"), "r2a": ("R² ajustada", "Adjusted R²"),
    "r2m": ("Pseudo R² (McFadden)", "Pseudo R² (McFadden)"), "ee": ("Errores estándar entre paréntesis.", "Standard errors in parentheses."),
    "ic": ("Intervalos de confianza al {} % entre corchetes.", "{}% confidence intervals in brackets."), "exp": ("Coeficientes exponenciados.", "Exponentiated coefficients."),
    "pond": ("Medias y porcentajes ponderados; n sin ponderar.", "Weighted means and percentages; unweighted n."), "ppor": ("Media (DE) o n (%).", "Mean (SD) or n (%)."),
    "porp": ("Valor p de", "p value from"), "est": ("Estimación", "Estimate"), "see": ("EE", "SE"), "beta": ("β est.", "Std. β"), "regre": ("Regresiones", "Regressions"),
    "covar": ("Correlaciones entre factores", "Factor correlations"), "escal": ("Índices escalados.", "Scaled indices."), "respuesta": ("Respuesta", "Response"),
    "cv": ("CV (%)", "CV (%)"), "precision": ("Precisión", "Precision"), "modelo": ("Modelo", "Model"), "diseno": ("Errores estándar con el diseño de la muestra.", "Design-based standard errors."),
    "ic_": ("IC {} %", "{}% CI"), "welch": ("t de Welch", "Welch t test"), "anova": ("ANOVA de Welch", "Welch ANOVA"), "ji": ("ji cuadrada", "chi-square"), "fisher": ("Fisher", "Fisher exact test"),
    "pearson": ("Correlaciones de Pearson, con los casos completos de cada par.", "Pearson correlations, pairwise complete cases."),
    "spearman": ("Correlaciones de Spearman, con los casos completos de cada par.", "Spearman correlations, pairwise complete cases."),
}
_LEY = "* p < .05, ** p < .01, *** p < .001."


def idioma(cual="es"):
    """Idioma de los encabezados y las notas: "es" o "en"."""
    if cual not in ("es", "en"):
        alto('idioma debe ser "es" o "en".')
    _LEN["i"] = int(cual == "en")


def _t(k, *x):
    return _T[k][_LEN["i"]].format(*x)


def _num(x, d=2):
    if x is None or x is pd.NA or not np.isfinite(float(x)):
        return ""
    s = f"{float(x):,.{d}f}"
    return s[1:] if re.fullmatch(r"-0[.]?0*", s) else s


def _p(p):
    return "" if p is None or not np.isfinite(p) else "< .001" if p < .001 else f"{p:.3f}".removeprefix("0")


def _est(p):
    return "" if p is None or not np.isfinite(p) else "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def _nombres(datos, etiquetas):
    """El nombre de cada variable: el que diste, el que dejó codificar() o la clave."""
    dic = {}
    if getattr(datos, "attrs", None) and {"diccionario", "encuestasMX"} & set(datos.attrs):
        from encuestasMX._base import dic_de
        q = dic_de(datos, False)
        if q is not None:
            dic.update({k: str(x).strip() for k, x in zip(q["variables"]["variable"], q["variables"]["descripcion"]) if isinstance(x, str) and x.strip()})
    dic.update(etiquetas or {})
    return lambda v: str(dic.get(v, v))


class Tabla:
    """Una tabla lista para en_word(). .cuerpo es el DataFrame ya con formato."""

    def __init__(self, cuerpo, titulo=None, nota=None, grupo=(), sangria=(), linea=None):
        self.cuerpo = cuerpo.reset_index(drop=True).fillna("").astype(str)
        self.titulo, self.grupo, self.sangria, self.linea = titulo, set(grupo), set(sangria), linea
        self.nota = " ".join(n for n in ([nota] if isinstance(nota, str) else nota or []) if n) or None

    def __repr__(self):
        c = self.cuerpo.copy()
        c.iloc[:, 0] = ["  " + v if i in self.sangria else v for i, v in enumerate(c.iloc[:, 0])]
        return "\n\n".join(x for x in (self.titulo, c.to_string(index=False), f"{_t('nota')} {self.nota}" if self.nota else None) if x)

    def _repr_html_(self):
        from html import escape
        n = self.cuerpo.shape[1]
        td = lambda v, j, e="", t="td", c=1: f'<{t} colspan="{c}" style="text-align:{"left" if j == 0 else "center"};padding:2px 8px;border:0;font-weight:400;{e}">{escape(v)}</{t}>'
        h = "".join(td(c, j, "border-top:1.5px solid;border-bottom:1px solid;" + ("font-style:italic;" if c in ("n", "p") else ""), "th") for j, c in enumerate(self.cuerpo.columns))
        f = []
        for i, r in enumerate(self.cuerpo.itertuples(index=False)):
            e = "border-top:1px solid;" if i == self.linea else ""
            e += "border-bottom:1.5px solid;" if i == len(self.cuerpo) - 1 else ""
            f.append("<tr style='background:none'>" + "".join(td(v, j, e + ("padding-left:22px;" if j == 0 and i in self.sangria else "")) for j, v in enumerate(r)) + "</tr>")
        pie = f"<div style='font-size:.85em;margin-top:4px'><i>{_t('nota')}</i> {escape(self.nota)}</div>" if self.nota else ""
        return f"<div style='font-family:\"Times New Roman\",serif'><i>{escape(self.titulo or '')}</i><table style='border-collapse:collapse'><thead><tr>{h}</tr></thead><tbody>{''.join(f)}</tbody></table>{pie}</div>"


# --- Tablas --------------------------------------------------------------------------------

def tabla_libre(datos, titulo=None, nota=None, decimales=2, nombres=None):
    """Cualquier DataFrame, tal como está."""
    d = pd.DataFrame(datos)
    d = d.drop(columns=[c for c in d.columns if c == "geometry"])
    if d.empty:
        alto("La tabla no tiene filas.")
    n = _nombres(d, nombres)
    o = {}
    for i, c in enumerate(d.columns):
        x = d.iloc[:, i]
        if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
            q = pd.to_numeric(x, errors="coerce").astype(float)
            k = 0 if (q.dropna() % 1 == 0).all() else decimales
            o[n(c)] = [_num(v, k) for v in q]
        else:
            o[n(c)] = ["" if pd.isna(v) else str(v) for v in x]
    return Tabla(pd.DataFrame(o), titulo, nota)


def _es_num(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype)


def _welch(gr):
    """ANOVA de Welch, igual que oneway.test() de R."""
    gr = [np.asarray(g, float) for g in gr if len(g) > 1]
    if len(gr) < 2:
        return np.nan
    n, m, v = (np.array(z, float) for z in zip(*((len(g), g.mean(), g.var(ddof=1)) for g in gr)))
    if (v == 0).any():
        return np.nan
    k, w = len(gr), n / v
    c = (w * m).sum() / w.sum()
    t = ((1 - w / w.sum()) ** 2 / (n - 1)).sum() / (k * k - 1)
    f = (w * (m - c) ** 2).sum() / (k - 1) / (1 + 2 * (k - 2) * t)
    return float(stats.f.sf(f, k - 1, 1 / (3 * t)))


def tabla_descriptivos(datos, variables=None, por=None, etiquetas=None, titulo=None, nota=None, decimales=2, prueba=True):
    """Descriptivos de un DataFrame o de un diseño de encuestasMX.disenar() (entonces van ponderados).

    por="sexo" abre una columna por grupo y agrega el valor p. Con un diseño no hay valor p: para eso usa la versión de R.
    """
    dis = datos if hasattr(datos, "peso") and hasattr(datos, "dentro") else None
    d = dis.datos if dis is not None else datos
    if not isinstance(d, pd.DataFrame):
        alto("datos debe ser un DataFrame o un diseño de disenar().")
    if variables is None:
        variables = [c for c in d.columns if c != por and c != "geometry"]
    variables = [variables] if isinstance(variables, str) else list(variables)
    mal = [v for v in [*variables, *([por] if por else [])] if v not in d.columns]
    if mal:
        alto(f"No encuentro: {y_lista(mal)}.")
    dentro = np.ones(len(d), bool) if dis is None else np.asarray(dis.dentro) & (dis.peso > 0)
    w = np.ones(len(d)) if dis is None else dis.peso
    n = _nombres(d, etiquetas)
    g = d[por].astype("category").cat if por else None
    cols = [(str(k), dentro & (g.codes.to_numpy() == i)) for i, k in enumerate(g.categories)] if por else []
    cols = [c for c in cols if c[1].any()]
    prueba = prueba and dis is None and len(cols) > 1
    f, grupo, sangria, pru = [], [], [], []

    def md(x, m):
        m = m & ~np.isnan(x)
        k = int(m.sum())
        if not k:
            return np.nan, np.nan, 0, np.nan, np.nan
        e = w[m] / w[m].sum()
        c = e @ x[m]
        return c, np.sqrt(e @ (x[m] - c) ** 2 * k / (k - 1)) if k > 1 else np.nan, k, x[m].min(), x[m].max()

    todos = [*cols, (_t("total"), dentro)] if por else [("", dentro)]
    for v in variables:
        s = d[v]
        if _es_num(s):
            x = pd.to_numeric(s).to_numpy(float, na_value=np.nan)
            if not por:
                c, de, k, a, z = md(x, dentro)
                f.append([n(v), _num(k, 0), _num(c, decimales), _num(de, decimales), _num(a, decimales), _num(z, decimales), _num((dentro & np.isnan(x)).sum(), 0)])
            else:
                p = np.nan
                if prueba:
                    q = [x[m & ~np.isnan(x)] for _, m in cols]
                    p = _welch(q)
                    pru.append(_t("welch" if len(q) == 2 else "anova"))
                f.append([n(v), *(f"{_num(r[0], decimales)} ({_num(r[1], decimales)})" if (r := md(x, m))[2] else "" for _, m in todos), _p(p)])
            continue
        c = s.astype("category").cat
        cod = c.codes.to_numpy()
        niv = [(i, str(z)) for i, z in enumerate(c.categories) if (dentro & (cod == i)).any()]
        grupo.append(len(f))
        if not por:
            f.append([n(v), _num((dentro & (cod >= 0)).sum(), 0), "", "", "", "", _num((dentro & (cod < 0)).sum(), 0)])
        else:
            p = np.nan
            if prueba and len(niv) > 1:
                t = np.array([[(m & (cod == i)).sum() for _, m in cols] for i, _ in niv])
                if (np.outer(t.sum(1), t.sum(0)) / t.sum() >= 5).all():
                    p = stats.chi2_contingency(t, correction=False)[1]
                    pru.append(_t("ji"))
                else:
                    p = _fisher(t)
                    pru.append(_t("fisher"))
            f.append([n(v), *[""] * len(todos), _p(p)])
        for i, z in niv:
            sangria.append(len(f))
            q = []
            for _, m in todos:
                b, a = m & (cod >= 0), m & (cod == i)
                q.append((int(a.sum()), 100 * w[a].sum() / w[b].sum() if b.any() else np.nan))
            f.append([z, _num(q[0][0], 0), f"{_num(q[0][1], 1)} %", "", "", "", ""] if not por else [z, *(f"{_num(a, 0)} ({_num(b, 1)})" if b == b else "" for a, b in q), ""])
    nb = "\u00a0"  # espacio que no se parte
    c = pd.DataFrame(f, columns=[_t("variable"), "n", _t("mediap"), _t("de"), _t("min"), _t("max"), _t("faltan")] if not por else [_t("variable"), *(f"{k} (n{nb}={nb}{_num(m.sum(), 0)})" for k, m in todos), "p"])
    ult = c.columns[-1]
    if (c[ult].isin(["", "0"])).all():
        c = c.drop(columns=ult)
    return Tabla(c, titulo, [_t("ppor") if por else None, _t("pond") if dis is not None else None, f"{_t('porp')} {', '.join(dict.fromkeys(pru))}." if pru else None, nota], grupo, sangria)


def _fisher(t):
    if t.shape == (2, 2):
        return float(stats.fisher_exact(t)[1])
    # Más de 2 × 2: Monte Carlo con los márgenes fijos, como fisher.test(simulate.p.value = TRUE)
    r = stats.random_table(t.sum(1), t.sum(0), seed=1)
    obs = r.logpmf(t)
    return float((1 + (r.logpmf(r.rvs(100000)) <= obs + 1e-7).sum()) / 100001)


def _parte(k):
    """C(educ, Treatment('x'))[T.Secundaria] → (educ, Secundaria)."""
    m = re.fullmatch(r"(?:C\()?(?:Q\(['\"])?([^,)'\"\[]+)(?:['\"]\))?(?:,.*)?\)?\[(?:T\.)?(.+)\]", k)
    if m:
        return m[1].strip(), m[2]
    m = re.fullmatch(r"Q\(['\"](.+)['\"]\)", k)
    return (m[1] if m else k), None


def tabla_modelos(modelos, etiquetas=None, estadistico="ee", exponenciar=False, estrellas=True, confianza=.95, decimales=2, constante=True, titulo=None, nota=None):
    """Uno o varios modelos de statsmodels lado a lado (OLS, WLS, Logit, GLM, OrderedModel, MixedLM…).

    modelos: un resultado, una lista o un diccionario {"Modelo 1": m1}. exponenciar=True da razones de momios o de tasas con su intervalo.
    """
    if not isinstance(modelos, dict):
        modelos = modelos if isinstance(modelos, (list, tuple)) else [modelos]
        modelos = {f"{_t('modelo')} {i + 1}": m for i, m in enumerate(modelos)}
    if not modelos:
        alto("Dame al menos un modelo.")
    if estadistico not in ("ee", "ic"):
        alto('estadistico debe ser "ee" o "ic".')
    estadistico = "ic" if exponenciar else estadistico
    saca, datos, refs = [], None, {}
    for q, m in modelos.items():
        if not hasattr(m, "params") or not hasattr(m, "conf_int"):
            alto(f"{q} no es un modelo ajustado de statsmodels.", "Acuérdate de .fit(): smf.ols(\"y ~ x\", datos).fit()")
        nom = list(getattr(m.params, "index", None) if hasattr(m.params, "index") else m.model.exog_names)
        ci = np.asarray(m.conf_int(alpha=1 - confianza), float)
        a = pd.DataFrame({"b": np.asarray(m.params, float), "se": np.asarray(m.bse, float)[: len(nom)], "p": np.asarray(m.pvalues, float)[: len(nom)], "li": ci[:, 0], "ls": ci[:, 1]}, index=nom)
        a = a[~a.index.isin([z for z in a.index if z.endswith(" Var") or " x " in z and z.endswith(" Cov")])]
        if exponenciar:
            a[["b", "li", "ls"]] = np.exp(a[["b", "li", "ls"]])
        saca.append(a)
        dat = getattr(getattr(m.model, "data", None), "frame", None)
        datos = dat if datos is None else datos
        di = getattr(getattr(m.model, "data", None), "design_info", None) or getattr(getattr(m.model, "data", None), "model_spec", None)
        for fac, info in (getattr(di, "factor_infos", None) or {}).items():
            if info.type == "categorical":
                refs[_parte(fac.name() + "[x]")[0]] = [str(c) for c in info.categories]
    n = _nombres(datos, etiquetas)
    es0 = lambda k: k in ("Intercept", "const")
    term = list(dict.fromkeys(k for a in saca for k in a.index))
    partes = {k: (k, None) if ":" in re.sub(r"\[.*?\]", "", k) else _parte(k) for k in term}
    orden = list(dict.fromkeys(partes[k][0] for k in term))
    term = sorted((k for k in term if not es0(k)), key=lambda k: orden.index(partes[k][0])) + ([k for k in term if es0(k)] if constante else [])
    f, grupo, sangria, vista = [], [], [], set()
    for k in term:
        v, z = partes[k]
        if z is not None and v not in vista:
            vista.add(v)
            grupo.append(len(f))
            usadas = {partes[q][1] for q in term if partes[q][0] == v}
            ref = next((c for c in refs.get(v, []) if c not in usadas), None)
            f.append([n(v) + (f" ({_t('ref')}: {ref})" if ref else ""), *[""] * len(saca)])
        if es0(k):
            e = _t("const")
        elif z is not None:
            e = z
            sangria.append(len(f))
        elif ":" in re.sub(r"\[.*?\]", "", k):
            e = " × ".join(n(a) if b is None else b for a, b in map(_parte, re.split(r":(?![^\[]*\])", k)))
        else:
            e = n(v)
        r1, r2 = [e], [""]
        for a in saca:
            if k not in a.index:
                r1.append(""), r2.append("")
                continue
            r = a.loc[k]
            r1.append(_num(r.b, decimales) + (_est(r.p) if estrellas else ""))
            r2.append(f"({_num(r.se, decimales)})" if estadistico == "ee" else f"[{_num(r.li, decimales)}, {_num(r.ls, decimales)}]")
        f += [r1, r2]
    linea = len(f)

    def dato(m, *q):
        for z in q:
            try:
                v = getattr(m, z)
                if v is not None and not callable(v) and np.isfinite(v):
                    return float(v)
            except Exception:
                pass
        return None

    pie = {"obs": [], "r2": [], "r2a": [], "r2m": [], "AIC": []}
    for m in modelos.values():
        pie["obs"].append(_num(dato(m, "nobs"), 0))
        pie["r2"].append(_num(dato(m, "rsquared"), 3))
        pie["r2a"].append(_num(dato(m, "rsquared_adj"), 3))
        ps = dato(m, "prsquared")
        if ps is None and hasattr(m, "llnull") and type(getattr(m.model, "family", None)).__name__ in ("Binomial", "Poisson"):
            ps = 1 - m.llf / m.llnull
        pie["r2m"].append(_num(ps, 3))
        # statsmodels no cuenta la varianza del error como parámetro; R sí, y así son comparables
        aic = dato(m, "aic")
        pie["AIC"].append(_num(aic + 2 if aic is not None and type(m.model).__name__ in ("OLS", "WLS", "GLS") else aic, 1))
    for k, v in pie.items():
        if any(v):
            f.append([k if k == "AIC" else _t(k), *v])
    return Tabla(pd.DataFrame(f, columns=[_t("variable"), *modelos]), titulo, [_t("exp") if exponenciar else None, _t("ee") if estadistico == "ee" else _t("ic", f"{confianza * 100:g}"), _LEY if estrellas else None, nota], grupo, sangria, linea)


def tabla_sem(modelo, etiquetas=None, decimales=2, estrellas=False, titulo=None, nota=None):
    """Un modelo de encuestasMX.ajustar_sem(): cargas, regresiones y correlaciones entre factores, con el ajuste en la nota."""
    P = getattr(modelo, "parametros", None)
    if P is None or "estandarizado" not in P:
        alto("modelo debe venir de encuestasMX.ajustar_sem().")
    n = _nombres(None, etiquetas)
    lat = list(dict.fromkeys(P.loc[P["op"] == "=~", "izquierda"]))
    f, grupo, sangria = [], [], []

    def uno(t, r):
        sangria.append(len(f))
        z = r["estandarizado"] / r["ee_estandarizado"] if r["ee_estandarizado"] else np.nan
        p, q = 2 * stats.norm.sf(abs(z)), 1.959964 * r["ee_estandarizado"]
        fija = not np.isfinite(r["error_estandar"]) or r["error_estandar"] == 0
        f.append([t, _num(r["estimacion"], decimales), "—" if fija else _num(r["error_estandar"], decimales), _num(r["estandarizado"], decimales) + (_est(p) if estrellas else ""),
                  f"[{_num(r['estandarizado'] - q, decimales)}, {_num(r['estandarizado'] + q, decimales)}]", _p(p)])

    def cab(t):
        grupo.append(len(f))
        f.append([t, *[""] * 5])

    for z in lat:
        cab(n(z))
        for _, r in P[(P["op"] == "=~") & (P["izquierda"] == z)].iterrows():
            uno(n(r["derecha"]), r)
    for que, k, fl in ((P["op"] == "~", "regre", None), ((P["op"] == "~~") & (P["izquierda"] != P["derecha"]) & P["izquierda"].isin(lat) & P["derecha"].isin(lat), "covar", "↔")):
        if que.any():
            cab(_t(k))
            for _, r in P[que].iterrows():
                uno(f"{n(r['izquierda'])} ↔ {n(r['derecha'])}" if fl else f"{n(r['derecha'])} → {n(r['izquierda'])}", r)
    i = modelo.indices
    p = i["p_escalada"]
    aj = (f"n = {_num(modelo.n, 0)}. χ²({_num(i['gl'], 0)}) = {_num(i['chi2_escalada'])}, p {'< .001' if p < .001 else '= ' + _p(p)}; CFI = {_num(i['cfi_escalado'], 3)}; "
          f"TLI = {_num(i['tli_escalado'], 3)}; RMSEA = {_num(i['rmsea_escalado'], 3)}; SRMR = {_num(i['srmr'], 3)}.")
    return Tabla(pd.DataFrame(f, columns=[_t("variable"), _t("est"), _t("see"), _t("beta"), _t("ic_", 95), "p"]), titulo, [aj, _t("escal"), _t("diseno"), _LEY if estrellas else None, nota], grupo, sangria)


def tabla_correlaciones(datos, variables=None, metodo="pearson", etiquetas=None, titulo=None, nota=None):
    """Media, desviación estándar y triángulo de correlaciones."""
    if metodo not in ("pearson", "spearman"):
        alto('metodo debe ser "pearson" o "spearman".')
    variables = list(variables) if variables is not None else [c for c in datos.columns if _es_num(datos[c])]
    if len(variables) < 2:
        alto("Se necesitan al menos dos variables numéricas.")
    n, X = _nombres(datos, etiquetas), datos[variables].astype(float)
    f = []
    for i, v in enumerate(variables):
        r = [f"{i + 1}. {n(v)}", _num(X[v].notna().sum(), 0), _num(X[v].mean()), _num(X[v].std())]
        for j, u in enumerate(variables[:-1]):
            if j > i:
                r.append("")
            elif j == i:
                r.append("—")
            else:
                q = X[[v, u]].dropna()
                c, p = (stats.pearsonr if metodo == "pearson" else stats.spearmanr)(q.iloc[:, 0], q.iloc[:, 1])
                r.append(f"{c:.2f}".replace("0.", ".", 1) + _est(p))
        f.append(r)
    return Tabla(pd.DataFrame(f, columns=[_t("variable"), "n", _t("media"), _t("de"), *map(str, range(1, len(variables)))]), titulo, [_t(metodo), _LEY, nota])


def tabla_estimaciones(est, decimales=1, etiquetas=None, titulo=None, nota=None, confianza=None):
    """Lo que devuelve encuestasMX.estimar(). El nivel de confianza se reconoce por el ancho del intervalo."""
    d = pd.DataFrame(est)
    if not {"estimacion", "error_estandar", "li", "ls"} <= set(d.columns):
        alto("Esta tabla no viene de estimar().", "Usa tabla_libre().")
    if confianza is None:
        z = ((d["ls"] - d["li"]) / 2 / d["error_estandar"].where(d["error_estandar"] > 0)).median()
        confianza = min(((abs(a - z), b) for a, b in ((1.645, 90), (1.96, 95), (2.576, 99))))[1] if z == z else 90
    n = _nombres(d, etiquetas)
    antes = [c for c in d.columns[: list(d.columns).index("estimacion")]]
    o = {(_t("respuesta") if c == "respuesta" else n(c)): d[c].astype(object).where(d[c].notna(), "").astype(str).tolist() for c in antes} or {" ": [_t("total")] * len(d)}
    o[_t("est")] = [_num(v, decimales) for v in d["estimacion"]]
    o[_t("see")] = [_num(v, decimales) for v in d["error_estandar"]]
    o[_t("ic_", confianza)] = [f"[{_num(a, decimales)}, {_num(b, decimales)}]" for a, b in zip(d["li"], d["ls"])]
    if "cv" in d:
        o[_t("cv")] = [_num(v, 1) for v in d["cv"]]
    if "n_muestra" in d:
        o["n"] = [_num(v, 0) for v in d["n_muestra"]]
    if "precision" in d:
        o[_t("precision")] = d["precision"].astype(str).tolist()
    return Tabla(pd.DataFrame(o), titulo, [_t("diseno"), nota])


# --- Figuras -------------------------------------------------------------------------------

_ANCHOS = {"columna": 8.5, "media": 12, "pagina": 17.5}


def _cm(a):
    if isinstance(a, str):
        if a not in _ANCHOS:
            alto('ancho debe ser "columna", "media", "pagina" o los centímetros.')
        return _ANCHOS[a]
    return float(a)


def _figmpl(g):
    """Figura de matplotlib, ejes, o gráfica de plotnine o seaborn."""
    if hasattr(g, "savefig") and hasattr(g, "get_size_inches"):
        return g
    if type(g).__module__.startswith("plotnine"):
        return g
    f = getattr(g, "figure", None)
    if f is not None and hasattr(f, "savefig"):
        return f
    alto("No reconozco esa gráfica.", "Dame una figura de matplotlib, seaborn o plotnine.")


def _dibuja(g, archivo, an, al, dpi):
    g = _figmpl(g)
    ext = Path(archivo).suffix[1:].lower() if not hasattr(archivo, "write") else "png"
    kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext in ("tif", "tiff") else {"pil_kwargs": {"quality": 95}} if ext in ("jpg", "jpeg") else {}
    if type(g).__module__.startswith("plotnine"):
        from plotnine import theme
        f = (g + theme(figure_size=(an / 2.54, al / 2.54), dpi=dpi)).draw()
        f.savefig(archivo, dpi=dpi, format=ext, **kw)
        import matplotlib.pyplot as plt
        plt.close(f)
        return
    antes, motor = g.get_size_inches().copy(), g.get_layout_engine()
    if motor is None and g.axes and all(a.get_subplotspec() is not None for a in g.axes):
        # Con otra medida los nombres de los ejes pueden quedar cortados: se reacomodan
        g.set_layout_engine("tight")
    try:
        g.set_size_inches(an / 2.54, al / 2.54)
        g.savefig(archivo, dpi=dpi, format=ext, facecolor=g.get_facecolor(), **kw)
    finally:
        g.set_size_inches(antes)
        if motor is None:
            g.set_layout_engine("none")


def _alto(g, an, al):
    if al is not None:
        return float(al)
    g = _figmpl(g)
    if hasattr(g, "get_size_inches"):
        w, h = g.get_size_inches()
        return an * h / w
    return an * .65


class _Figura:
    def __init__(self, g, titulo, nota, ancho, alto_):
        self.g, self.titulo, self.nota, self.ancho = g, titulo, nota, _cm(ancho)
        self.alto = _alto(g, self.ancho, alto_)


def figura(grafica, titulo=None, nota=None, ancho=16.5, alto=None):
    """Una gráfica con su título y su nota, para en_word(). El alto sale de la proporción de la gráfica."""
    return _Figura(grafica, titulo, nota, ancho, alto)


def guardar_figura(grafica, archivo, formatos=None, ancho="pagina", alto=None, dpi=300, mensajes=True):
    """Un archivo por formato, con la medida y la resolución que pide la revista.

    guardar_figura(fig, "figura1", ["tiff", "pdf"], ancho="columna", dpi=600)
    """
    r = Path(archivo)
    ok = {"png", "tif", "tiff", "jpg", "jpeg", "pdf", "svg"}
    ext = r.suffix[1:].lower()
    base = r.with_suffix("") if ext in ok else r
    formatos = [formatos] if isinstance(formatos, str) else list(formatos or [ext if ext in ok else "png"])
    mal = [f for f in formatos if f.lower() not in ok]
    if mal:
        raise ErrorMx(f"No conozco el formato {y_lista(mal)}.")
    an = _cm(ancho)
    al = _alto(grafica, an, alto)
    s = [f"{base}.{f.lower()}" for f in formatos]
    for a in s:
        _dibuja(grafica, a, an, al, dpi)
    pix = any(f.lower() not in ("pdf", "svg") for f in formatos)
    avisar(mensajes, "✔", f"Guardé {y_lista(Path(a).name for a in s)}: {an:g} × {al:.1f} cm" + (f", {an / 2.54 * dpi:.0f} × {al / 2.54 * dpi:.0f} px a {dpi} dpi." if pix else "."))
    if pix and dpi < 300:
        avisar(mensajes, "!", "Casi todas las revistas piden al menos 300 dpi.")
    return s if len(s) > 1 else s[0]


def con_cuadricula(mapa, crs=6372, lineas=True, escala=True, norte=True, titulos=True, cada=None, color="#8A8A7C", letra=8):
    """Coordenadas, líneas, escala y norte sobre un mapa: el de mapa_rapido() o tus ejes de geopandas.

    crs: la proyección en que está dibujado (los de contextoMX usan 6372). titulos=False quita los textos que en un artículo van fuera de la imagen.
    """
    necesita("geopandas", "matplotlib")
    from pyproj import Geod, Transformer
    fig = mapa if hasattr(mapa, "axes") and hasattr(mapa, "savefig") else mapa.figure
    ax = fig.axes[0] if fig is mapa else mapa
    ax.apply_aspect()
    x0, x1, y0, y1 = *ax.get_xlim(), *ax.get_ylim()
    ida, vuelta = Transformer.from_crs(crs, 4326, always_xy=True), Transformer.from_crs(4326, crs, always_xy=True)
    t = np.linspace(0, 1, 40)
    bx = np.r_[x0 + (x1 - x0) * t, x0 + (x1 - x0) * t, np.full(40, x0), np.full(40, x1)]
    by = np.r_[np.full(40, y0), np.full(40, y1), y0 + (y1 - y0) * t, y0 + (y1 - y0) * t]
    lo, la = ida.transform(bx, by)
    a, b, c, d = lo.min(), lo.max(), la.min(), la.max()
    if not np.isfinite([a, b, c, d]).all() or b - a > 200:
        alto("Esas coordenadas no corresponden a la proyección.", f"Dime en cuál está tu mapa con crs= (ahora es {crs}).")
    pasos = [20, 10, 5, 2, 1, .5, .25, 1 / 6, 1 / 12, 1 / 30, 1 / 60, 1 / 120, 1 / 360]
    cada = cada or next((p for p in pasos if p <= min(b - a, d - c) / 3 * 1.15), 1 / 360)

    def gra(v, neg, pos):
        m = round(abs(v) * 60, 2)
        g, r = int(m // 60), round(m % 60, 2)
        return f"{g}°" + (f"{r:g}′" if r else "") + f" {neg if v < 0 else pos}"

    vals = lambda p, q: [k * cada for k in range(math.ceil(p / cada - 1e-9), math.floor(q / cada + 1e-9) + 1)]
    ax.set_xlim(x0, x1), ax.set_ylim(y0, y1)
    ax.set_axis_on()
    marcas = {0: [], 1: []}
    for eje, vs in ((0, vals(a, b)), (1, vals(c, d))):
        for v in vs:
            u = np.linspace(c, d, 80) if eje == 0 else np.linspace(a, b, 80)
            X, Y = vuelta.transform(*((np.full(80, v), u) if eje == 0 else (u, np.full(80, v))))
            if lineas:
                ax.plot(X, Y, color=color, lw=.45, zorder=6, scalex=False, scaley=False)
            # Dónde cruza el borde de abajo (longitudes) o el de la izquierda (latitudes)
            fijo, otro, borde, m0, m1 = (Y, X, y0, x0, x1) if eje == 0 else (X, Y, x0, y0, y1)
            s = np.where(np.diff(np.sign(fijo - borde)) != 0)[0]
            if len(s):
                i = s[0]
                w = otro[i] + (borde - fijo[i]) / (fijo[i + 1] - fijo[i]) * (otro[i + 1] - otro[i])
                if m0 <= w <= m1:
                    marcas[eje].append((w, gra(v, *(("W" if _LEN["i"] else "O", "E") if eje == 0 else ("S", "N")))))
    ax.set_xticks([m[0] for m in marcas[0]], [m[1] for m in marcas[0]])
    ax.set_yticks([m[0] for m in marcas[1]], [m[1] for m in marcas[1]], rotation=90, va="center")
    ax.tick_params(labelsize=letra, labelcolor="#4A4A4A", color=color, length=3, width=.6)
    ax.set_xlabel(""), ax.set_ylabel("")
    ax.set_facecolor("none")
    for s in ax.spines.values():
        s.set(visible=True, color=color, linewidth=.8)
    if not titulos:
        for x in list(fig.texts):
            x.remove()
        if fig._suptitle is not None:
            fig._suptitle.set_text("")
        for x in ("left", "center", "right"):
            ax.set_title("", loc=x)
    # Las etiquetas de la izquierda y de abajo necesitan lugar
    if fig is mapa:
        p, (fw, fh) = ax.get_position(original=True), fig.get_size_inches()
        q = (letra * 1.9 + 4) / 72
        ax.set_position([p.x0 + q / fw, p.y0 + q / fh, p.width - q / fw, (p.height if titulos else .97 - p.y0) - q / fh])
    if escala:
        # Cuántos metros reales mide el mapa a media altura
        (l0, l1), (p0, p1) = ida.transform([x0, x1], [(y0 + y1) / 2] * 2)
        km = Geod(ellps="WGS84").inv(l0, p0, l1, p1)[2] / 1000
        m = 10 ** math.floor(math.log10(km * .25))
        k = max(z * m for z in (1, 2, 5) if z * m <= km * .25)
        an, h = k / km * (x1 - x0), (y1 - y0) * .009
        ex, ey = x0 + (x1 - x0) * .03, y0 + (y1 - y0) * .025
        for i in range(4):
            ax.fill_between([ex + an * i / 4, ex + an * (i + 1) / 4], ey, ey + h, facecolor="black" if i % 2 == 0 else "white", edgecolor="black", lw=.5, zorder=8)
        ax.set_xlim(x0, x1), ax.set_ylim(y0, y1)
        ax.text(ex + an + (x1 - x0) * .012, ey + h / 2, f"{k:g} km", size=letra, va="center", zorder=8)
    if norte:
        cx, cy = x0 + (x1 - x0) * .945, y0 + (y1 - y0) * .9
        lon, lat = ida.transform(cx, cy)
        nx, ny = vuelta.transform(lon, lat + .01)
        g = math.atan2(nx - cx, ny - cy)
        L = min(x1 - x0, y1 - y0) * .035
        R = lambda p, q: (cx + p * math.cos(g) + q * math.sin(g), cy - p * math.sin(g) + q * math.cos(g))
        from matplotlib.patches import Polygon
        ax.add_patch(Polygon([R(0, L), R(-L * .5, -L), R(0, -L * .55)], fc="black", ec="black", lw=.5, zorder=8))
        ax.add_patch(Polygon([R(0, L), R(L * .5, -L), R(0, -L * .55)], fc="white", ec="black", lw=.5, zorder=8))
        ax.text(*R(0, L * 1.15), "N", size=letra, ha="center", va="bottom", zorder=8)
    return mapa


# --- De la tabla a Word --------------------------------------------------------------------

def _anchos(t, tam):
    a = []
    for j, c in enumerate(t.cuerpo.columns):
        x = [v for i, v in enumerate(t.cuerpo.iloc[:, j]) if not (j == 0 and i in t.grupo)]
        a.append(max([len(v) for v in x] + [len(p) for p in c.split(" ")] + [math.ceil(len(c) / 2)]) * tam * .0187 + .38)
    a[0] = min(max(a[0] + (.4 if t.sangria else 0), 2.5), 7)
    return np.maximum(a, 1.2)


def _medidas(t, tam, ancho):
    a = _anchos(t, tam)
    while a.sum() > ancho and tam > 8:
        tam -= .5
        a = _anchos(t, tam)
    if a.sum() > ancho:
        a = a * ancho / a.sum()
    elif a.sum() > ancho * .75:
        a[0] += ancho - a.sum()
    return a, tam


def _pon_tabla(doc, t, letra, tam, ancho):
    from docx.enum.table import WD_ALIGN_VERTICAL
    from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
    from docx.oxml import OxmlElement as el
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt
    a, tam = _medidas(t, tam, ancho)
    n, k = t.cuerpo.shape
    w = doc.add_table(rows=n + 1, cols=k)
    w.autofit = False
    pr = w._tbl.tblPr
    mar = el("w:tblCellMar")
    for l in ("left", "right"):
        e = el(f"w:{l}")
        e.set(qn("w:w"), "60"), e.set(qn("w:type"), "dxa")
        mar.append(e)
    pr.append(mar) if pr.find(qn("w:tblLook")) is None else pr.find(qn("w:tblLook")).addprevious(mar)
    for j, g in enumerate(w._tbl.tblGrid.findall(qn("w:gridCol"))):
        g.set(qn("w:w"), str(round(a[j] * 567)))
    filas = [list(t.cuerpo.columns), *t.cuerpo.values.tolist()]
    for i, (r, vals) in enumerate(zip(w.rows, filas)):
        rp = r._tr.get_or_add_trPr()
        rp.append(el("w:cantSplit"))
        if i == 0:
            rp.append(el("w:tblHeader"))
        cel = list(r.cells)
        for j, c in enumerate(cel):
            c.width = Cm(a[j])
            p = c.paragraphs[0]
            p.alignment = AL.LEFT if j == 0 else AL.CENTER
            q = p.paragraph_format
            q.space_before = q.space_after = Pt(1.5)
            q.line_spacing = 1
            q.keep_with_next = n <= 25 or i == 0
            if j == 0 and i - 1 in t.sangria:
                q.left_indent = Cm(.4)
            u = p.add_run(vals[j])
            u.font.name, u.font.size = letra, Pt(tam)
            u._r.rPr.rFonts.set(qn("w:cs"), letra), u._r.rPr.rFonts.set(qn("w:eastAsia"), letra)
            u.italic = True if i == 0 and vals[j] in ("n", "p") else None
            b = {}
            if i == 0:
                b = {"top": 8, "bottom": 4}
                c.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM
            if t.linea is not None and i - 1 == t.linea:
                b["top"] = 4
            if i == n:
                b["bottom"] = 8
            if b:
                tb = el("w:tcBorders")
                for l in ("top", "bottom"):
                    if l in b:
                        e = el(f"w:{l}")
                        for x, y in (("val", "single"), ("sz", str(b[l])), ("space", "0"), ("color", "000000")):
                            e.set(qn(f"w:{x}"), y)
                        tb.append(e)
                tp, va = c._tc.get_or_add_tcPr(), c._tc.tcPr.find(qn("w:vAlign"))
                tp.append(tb) if va is None else va.addprevious(tb)
        if i - 1 in t.grupo:
            # Un renglón de grupo sin cifras ocupa todo el ancho, para que su nombre no se parta
            h = next((j for j in range(1, k) if vals[j]), k)
            if h > 1:
                m = cel[0].merge(cel[h - 1])
                for x in m.paragraphs[1:]:
                    x._p.getparent().remove(x._p)


def _campo(p, k, fuente):
    """El número es un campo de Word (SEQ): si mueves o borras una tabla, se renumera con F9."""
    from docx.oxml import OxmlElement as el
    from docx.oxml.ns import qn
    num, texto = k
    for tipo, tx in (("begin", None), (None, f" SEQ {texto} \\* ARABIC "), ("separate", None), ("t", str(num)), ("end", None)):
        r = p.add_run()
        fuente(r, bold=True)
        if tipo in ("begin", "separate", "end"):
            e = el("w:fldChar")
            e.set(qn("w:fldCharType"), tipo)
        elif tipo is None:
            e = el("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = tx
        else:
            e = el("w:t")
            e.text = tx
        r._r.append(e)


def en_word(*cosas, archivo="resultados.docx", letra="Times New Roman", tam=10, dpi=300, una_por_pagina=False, mensajes=True):
    """Todas las tablas y figuras que quieras, numeradas, en un solo Word que se puede editar.

    Acepta tablas de este módulo, figuras, DataFrames y modelos. Las tablas anchas van en hojas horizontales.
    """
    import importlib.util
    if importlib.util.find_spec("docx") is None:
        alto("Para esto hace falta python-docx.", "Instálalo con: pip install python-docx")
    from io import BytesIO

    from docx import Document
    from docx.enum.section import WD_ORIENT, WD_SECTION
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt, RGBColor
    if len(cosas) == 1 and isinstance(cosas[0], (list, tuple)):
        cosas = cosas[0]
    if not cosas:
        alto("Dame al menos una tabla o una figura.")
    X = []
    for x in cosas:
        if isinstance(x, (Tabla, _Figura)):
            X.append(x)
        elif isinstance(x, pd.DataFrame):
            X.append(tabla_estimaciones(x) if {"estimacion", "error_estandar", "li", "ls"} <= set(x.columns) else tabla_libre(x))
        elif hasattr(x, "parametros") and hasattr(x, "indices"):
            X.append(tabla_sem(x))
        elif hasattr(x, "params") and hasattr(x, "conf_int"):
            X.append(tabla_modelos(x))
        else:
            X.append(figura(x))
    archivo = str(archivo) if str(archivo).lower().endswith(".docx") else f"{archivo}.docx"
    doc = Document()
    e = doc.styles["Normal"]
    e.font.name, e.font.size = letra, Pt(11)
    e.element.rPr.rFonts.set(qn("w:eastAsia"), letra)
    e.paragraph_format.space_after = Pt(0)
    acosta = [isinstance(x, Tabla) and _anchos(x, max(tam - 1, 8)).sum() > 16.5 for x in X]

    def hoja(s, h):
        s.orientation = WD_ORIENT.LANDSCAPE if h else WD_ORIENT.PORTRAIT
        s.page_width, s.page_height = (Inches(11), Inches(8.5)) if h else (Inches(8.5), Inches(11))
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)

    def fuente(r, tam=11, **k):
        r.font.name, r.font.size, r.font.color.rgb = letra, Pt(tam), RGBColor(0, 0, 0)
        for a, b in k.items():
            setattr(r, a, b)

    def par(antes=0, despues=3, sigue=True):
        p = doc.add_paragraph()
        f = p.paragraph_format
        f.space_before, f.space_after, f.keep_with_next, f.line_spacing = Pt(antes), Pt(despues), sigue, 1
        return p

    hoja(doc.sections[0], acosta[0])
    cuenta = {"tabla": 0, "figura": 0}
    for i, x in enumerate(X):
        cambia = i > 0 and acosta[i] != acosta[i - 1]
        if cambia:
            hoja(doc.add_section(WD_SECTION.NEW_PAGE), acosta[i])
        w = 22.8 if acosta[i] else 16.5
        k = "tabla" if isinstance(x, Tabla) else "figura"
        cuenta[k] += 1
        p = par(18 if i and not cambia and not una_por_pagina else 0)
        if i and una_por_pagina and not cambia:
            p.paragraph_format.page_break_before = True
        fuente(p.add_run(_t(k) + " "), bold=True)
        _campo(p, (cuenta[k], _t(k)), fuente)
        if x.titulo:
            fuente(par(despues=6).add_run(x.titulo), italic=True)
        if k == "tabla":
            _pon_tabla(doc, x, letra, tam, w)
        else:
            an = min(x.ancho, w)
            al = x.alto * an / x.ancho
            if al > 20:
                an, al = an * 20 / al, 20
            b = BytesIO()
            _dibuja(x.g, b, an, al, dpi)
            b.seek(0)
            im = par(sigue=bool(x.nota)).add_run().add_picture(b, width=Cm(an))
            im._inline.docPr.set("descr", x.titulo or "")
        if x.nota:
            p = par(4, 3, False)
            fuente(p.add_run(_t("nota") + " "), 9, italic=True)
            fuente(p.add_run(x.nota), 9)
        elif k == "tabla":
            # Word une dos tablas seguidas si no hay un párrafo en medio
            par(0, 0, False).paragraph_format.line_spacing = Pt(4)
    try:
        doc.save(archivo)
    except PermissionError:
        alto(f"No pude escribir {archivo}.", "¿Lo tienes abierto en Word? Ciérralo y vuelve a intentar.")
    a, b = cuenta["tabla"], cuenta["figura"]
    avisar(mensajes, "✔", f"Guardé {archivo}: {a} {'tabla' if a == 1 else 'tablas'} y {b} {'figura' if b == 1 else 'figuras'}.")
    return archivo


def en_excel(*tablas, archivo="resultados.xlsx", mensajes=True):
    """Las mismas tablas, una por hoja de Excel."""
    necesita("openpyxl")
    with pd.ExcelWriter(archivo) as w:
        for i, t in enumerate(tablas):
            (t.cuerpo if isinstance(t, Tabla) else pd.DataFrame(t)).to_excel(w, sheet_name=f"{_t('tabla')} {i + 1}", index=False)
    avisar(mensajes, "✔", f"Guardé {archivo}.")
    return archivo
