"""Estimaciones por AGEB y por manzana, apoyadas en el Censo. Mismo método que estimar_local() de R."""
import re

import numpy as np
import pandas as pd
from scipy import optimize, stats

from territorioMX._comun import alto, avisar, num, y_lista

from . import _base as b
from ._diseno import Diseno

_si = lambda c: lambda d: (d[c] == "Sí").where(d[c].notna())
_PUENTE = {
    "pct_viv_internet": (["internet"], _si("internet")), "pct_viv_computadora": (["computadora"], _si("computadora")), "pct_viv_celular": (["celular"], _si("celular")),
    "pct_viv_television": (["television"], _si("television")), "pct_viv_refrigerador": (["refrigerador"], _si("refrigerador")), "pct_viv_lavadora": (["lavadora"], _si("lavadora")),
    "pct_viv_microondas": (["microondas"], _si("microondas")), "pct_viv_moto": (["motocicleta"], _si("motocicleta")),
    "pct_viv_auto": (["automovil", "camioneta"], lambda d: ((d["automovil"] == "Sí") | (d["camioneta"] == "Sí")).where((d["automovil"].notna() & d["camioneta"].notna()) | (d["automovil"] == "Sí") | (d["camioneta"] == "Sí"))),
    "pct_viv_un_dormitorio": (["cuartos_dormir"], lambda d: (lambda x: (x == 1).where(x.notna()))(pd.to_numeric(d["cuartos_dormir"].astype(object), errors="coerce"))),
    "pct_viv_agua_entubada": (["agua_entubada"], lambda d: (d["agua_entubada"] != "No tiene agua entubada").where(d["agua_entubada"].notna())),
    "pct_viv_piso_tierra": (["piso"], lambda d: (d["piso"] == "Tierra").where(d["piso"].notna())),
}


def _grupos(g, *x):
    n = int(g.max()) + 1
    return [np.bincount(g, v, n) for v in x]


def _entre(r, g, w):
    """Varianza entre conglomerados por momentos, sin el ruido de entrevistar a pocos hogares."""
    k = np.bincount(g).astype(float)
    a, c = _grupos(g, w * r, w)
    m = a / c
    dentro = ((r - m[g]) ** 2).sum() / max(len(r) - len(k), 1)
    n0 = (k.sum() - (k**2).sum() / k.sum()) / (len(k) - 1)
    return max(((k * (m - (k * m).sum() / k.sum()) ** 2).sum() / (len(k) - 1) - dentro) / n0, 0), dentro


def _independientes(X):
    """Columnas que no son combinación de las anteriores."""
    usa = []
    Q = np.empty((len(X), 0))
    for j in range(X.shape[1]):
        v = X[:, j] - Q @ (Q.T @ X[:, j])
        v = v - Q @ (Q.T @ v)
        if np.linalg.norm(v) > 1e-7 * max(np.linalg.norm(X[:, j]), 1e-300):
            usa.append(j)
            Q = np.column_stack([Q, v / np.linalg.norm(v)])
    return usa


def _minimos(X, y, w, g):
    usa = _independientes(X * np.sqrt(w)[:, None])
    X = X[:, usa]
    A = np.linalg.inv(X.T @ (X * w[:, None]))
    be = A @ (X.T @ (w * y))
    r = y - X @ be
    u = np.column_stack(_grupos(g, *(X * (w * r)[:, None]).T))
    m = len(u)
    return be, A @ (u.T @ u) @ A * m / max(m - 1, 1), r, usa


def _ajuste(m, D, Z, ent, mun, s):
    """Mínimos cuadrados generalizados con efectos de estado, municipio y AGEB; la varianza va por bloques de estado."""
    p = Z.shape[1]
    ZZ, Zy, ld, P = np.zeros((p, p)), np.zeros(p), 0.0, {}
    for e in pd.unique(ent):
        i = np.flatnonzero(ent == e)
        V = s[0] + s[1] * (mun[i][:, None] == mun[i][None]) + np.diag(s[2] + D[i])
        Vi = np.linalg.inv(V)
        ld += np.linalg.slogdet(V)[1]
        A = Vi @ Z[i]
        ZZ += Z[i].T @ A
        Zy += A.T @ m[i]
        P[e] = (i, Vi)
    F = np.linalg.inv(ZZ)
    be = F @ Zy
    r = m - Z @ be
    q = sum(r[i] @ Vi @ r[i] for i, Vi in P.values())
    return P, F, be, r, -.5 * (ld + np.linalg.slogdet(ZZ)[1] + q)


def _contexto(m, D, Z, ent, mun, ajuste=True):
    """REML con el ajuste de Li y Lahiri: con pocas AGEB, la varianza entre ellas no se va a cero y el error no queda corto."""
    v = m.var(ddof=1)
    f = lambda l: 1e10 if (l > np.log(v) + 4).any() else -_ajuste(m, D, Z, ent, mun, np.maximum(np.exp(l), v * 1e-7))[4] - ajuste * l[2]
    o = optimize.minimize(f, np.log(np.array([.1, .2, .3]) * v), method="Nelder-Mead", options={"maxiter": 400, "fatol": 1e-6, "xatol": 1e-5})
    s = np.maximum(np.exp(o.x), v * 1e-7)
    s[s < v * 1e-5] = 0
    return s, _ajuste(m, D, Z, ent, mun, s)


def _predice(s, a, Zt, ent_t, mun_t, k_t, k, mun, Z):
    P, F, be, r, _ = a
    est, mse, hechos = Zt @ be, np.full(len(Zt), s.sum()), np.zeros(len(Zt), bool)
    for e, (i, Vi) in P.items():
        j = np.flatnonzero(ent_t == e)
        if not len(j):
            continue
        C = s[0] + s[1] * (mun_t[j][:, None] == mun[i][None]) + s[2] * (k_t[j][:, None] == k[i][None])
        CV = C @ Vi
        est[j] += CV @ r[i]
        G = Zt[j] - CV @ Z[i]
        mse[j] += -(CV * C).sum(1) + ((G @ F) * G).sum(1)
        hechos[j] = True
    mse[~hechos] += ((Zt[~hechos] @ F) * Zt[~hechos]).sum(1)
    return est, np.maximum(mse, 0)


def estimar_local(diseno, variable, censo, respuesta=None, ageb=None, puente=None, covariables=None, ajustar_a=None, confianza=.90, mensajes=True):
    """Lleva una variable de la encuesta a las AGEB urbanas y a las manzanas, con el error y la confiabilidad de cada cifra.

    censo: tabla de contextoMX.censo_local() con las AGEB o manzanas que quieres. Con la ENSANUT 2021 a 2024 usa la AGEB de
    cada entrevista (la clave de la UPM); con otras encuestas necesita puente: qué preguntas están también en el Censo, por
    ejemplo {"pct_viv_internet": lambda d: d["p4_4"] == "Sí"}. Para manzanas siempre hace falta puente.

    uso dice si conviene publicar cada cifra. r.attrs["acierto"] es la correlación esperada con el valor verdadero en las AGEB
    sin entrevistas, dentro de cada estado. Conviene que el diseño sea de todo el país aunque sólo pidas un lugar.
    """
    if not isinstance(diseno, Diseno):
        alto("diseno debe venir de disenar().")
    d, a = diseno.datos, diseno.marca or {}
    if variable not in d:
        alto(f"No encontré la variable {variable} en la encuesta.")
    if not isinstance(censo, pd.DataFrame) or not {"cvegeo", "viviendas"} <= set(censo) or not censo["cvegeo"].str.len().isin([13, 16]).all():
        alto("censo debe venir de contextoMX.censo_local().")
    manzana = len(censo["cvegeo"].iloc[0]) == 16
    w = np.where(diseno.dentro, diseno.peso, 0.0)
    s = d[variable]
    if isinstance(s.dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(s):
        t = s.astype(object)
        hay = [x for x in pd.unique(t.dropna())]
        if respuesta is None and all(isinstance(x, str) for x in hay) and set(hay) <= {"Sí", "No"}:
            respuesta = "Sí"
        if respuesta is None and set(hay) <= {True, False}:
            respuesta = True
        if respuesta not in hay:
            alto(f"Dime qué respuesta de {variable} quieres con respuesta=.", f"Las hay: {y_lista(hay[:8])}.")
        y = np.where(t.isna(), np.nan, (t == respuesta).astype(float))
    else:
        y = pd.to_numeric(s).to_numpy(float, na_value=np.nan)
    pct = bool(np.isin(y[~np.isnan(y)], (0, 1)).all())
    y = 100 * y if pct else y
    upm = diseno.upm
    ensanut = a.get("encuesta") == "ensanut"
    if ageb is None and ensanut and "upm" in d:
        ageb = "upm"
    clave = None
    if isinstance(ageb, str):
        if ageb not in d:
            alto(f"No encontré la columna {ageb}.")
        clave = d[ageb].astype(str).str.extract(r"([0-9]{9}[0-9A-Z]{4})$", expand=False).to_numpy(object)
    pu, usan = {}, {}
    if puente is not None:
        mal = [k for k in puente if k not in censo]
        if mal:
            alto(f"Estas variables del puente no están en censo: {y_lista(mal)}.", "Los nombres deben ser los de contextoMX.censo_local().")
        pu = dict(puente)
    elif ensanut:
        pu = {k: f for k, (c, f) in _PUENTE.items() if set(c) <= set(d) and k in censo}
        usan = {k: c for k, (c, f) in _PUENTE.items()}
    X, nx = None, []
    for k, f in pu.items():
        v = d.eval(f, engine="python") if isinstance(f, str) else f(d)
        v = pd.Series(v)
        boleano = pd.api.types.is_bool_dtype(v) or set(pd.unique(v.dropna())) <= {True, False} and v.dtype == object
        v = pd.to_numeric(v.astype(object), errors="coerce").to_numpy(float) * (100 if boleano else 1)
        if variable in usan.get(k, []) or not np.nanstd(v) > 0 or np.nanmax(np.abs(np.nan_to_num(v - y, nan=0))) == 0:
            continue
        nx.append(k)
        X = v[:, None] if X is None else np.column_stack([X, v])
    if manzana and X is None:
        alto("Para llegar a la manzana necesito puente: qué preguntas de la encuesta están también en el Censo.", 'Por AGEB sí puedo: usa censo_local(nivel="ageb").')
    if clave is not None or manzana:
        import contextoMX as cx
    if manzana:
        C = cx.censo_local(municipio=list(pd.unique(censo["cvegeo"].str[:5])), mensajes=False)
        C = C[C["cvegeo"].isin(censo["cvegeo"].str[:13])]
    else:
        C = censo
    C = C[C["viviendas"] > 0].reset_index(drop=True)
    ok0 = ~np.isnan(y) & (w > 0)
    if clave is not None:
        cl = pd.Series(clave)
        ok = ok0 & cl.notna().to_numpy()
        cen = cx.censo_local(sorted(set(cl[ok].str[:2])), mensajes=False)
        ok &= cl.isin(cen["cvegeo"]).to_numpy()
        if cl[ok].nunique() < 30:
            if X is None:
                alto(f"Menos de 30 AGEB de {ageb} están en el Censo: no alcanza para un modelo.")
            clave = None
    if clave is None and X is None:
        alto("Esta encuesta no dice la AGEB de cada entrevista.", "Usa puente= para indicar qué preguntas están también en el Censo.")
    nt = np.zeros(len(C), int)
    if clave is not None:
        g, uk = pd.factorize(clave[ok])
        uk = np.asarray(uk, object)
        ww, yy, n = w[ok], y[ok], np.bincount(g)
        sw, wy, w2 = _grupos(g, ww, ww * yy, ww**2)
        m = wy / sw
        D = ((yy - m[g]) ** 2).sum() / (len(yy) - len(uk)) * w2 / sw**2
        fuera = {"cvegeo", "cve_ent", "cvegeo_mun", "cvegeo_ageb", "poblacion", "viviendas"}
        cv = [c for c in cen.columns if c not in fuera] if covariables is None else list(covariables)
        mal = [c for c in cv if c not in cen]
        if mal:
            alto(f"Estas covariables no están en el Censo: {y_lista(mal)}.")
        Z, Zt = cen.set_index("cvegeo").loc[uk, cv].to_numpy(float), C[cv].to_numpy(float)
        med = np.nanmedian(Z, axis=0)
        Z, Zt = np.where(np.isnan(Z), med, Z), np.where(np.isnan(Zt), med, Zt)
        vive = Z.std(0) > 0
        Z, Zt, cv = Z[:, vive], Zt[:, vive], [c for c, q in zip(cv, vive) if q]
        # Fuera de lo que vio la muestra no se extrapola
        Zt = np.clip(Zt, Z.min(0), Z.max(0))
        mu, ds = Z.mean(0), Z.std(0, ddof=1)
        Z, Zt = (Z - mu) / ds, (Zt - mu) / ds
        tope = max(2, len(uk) // 12)
        if Z.shape[1] > tope:
            q = np.argsort(-np.abs([np.corrcoef(z, m)[0, 1] for z in Z.T]), kind="stable")[:tope]
            Z, Zt, cv = Z[:, q], Zt[:, q], [cv[i] for i in q]
        Z, Zt = np.column_stack([np.ones(len(Z)), Z]), np.column_stack([np.ones(len(Zt)), Zt])
        q = _independientes(Z)
        Z, Zt, cv = Z[:, q], Zt[:, q], [cv[i - 1] for i in q if i]
        ent, mun = np.array([k[:2] for k in uk]), np.array([k[:5] for k in uk])
        va, aj = _contexto(m, D, Z, ent, mun)
        kt = C["cvegeo"].to_numpy(object)
        e, v = _predice(va, aj, Zt, np.array([k[:2] for k in kt]), np.array([k[:5] for k in kt]), kt, uk, mun, Z)
        # Validación cruzada: cada AGEB se predice sin sus entrevistas
        h = np.array([sum((ord(c) * (7 + (i + 1) * 31)) % 997 for i, c in enumerate(k)) for k in uk])
        o = np.empty(len(h), int)
        o[np.argsort(h, kind="stable")] = np.arange(1, len(h) + 1)
        pl_, pc = o % 10, np.zeros(len(uk))
        for i in range(10):
            te, tr = pl_ == i, pl_ != i
            pc[te] = _predice(va, _ajuste(m[tr], D[tr], Z[tr], ent[tr], mun[tr], va), Z[te], ent[te], mun[te], uk[te], uk[tr], mun[tr], Z[tr])[0]
        # Se mide dentro de cada estado: adivinar que dos estados difieren no ayuda a distinguir sus AGEB
        ie = pd.factorize(ent)[0]
        ne = np.bincount(ie)
        cen_ = lambda q: q - (np.bincount(ie, q) / ne)[ie]
        dm, dp, den = cen_(m), cen_(pc), len(m) - len(ne)
        vt = (dm**2).sum() / den - D.mean()
        acierto = float(np.clip((dm * dp).sum() / den / np.sqrt((dp**2).sum() / den * vt), 0, 1)) if vt > 0 and pc.std() > 0 else 0.0
        nt = C["cvegeo"].map(dict(zip(uk, n))).fillna(0).to_numpy(int)
        info = {"camino": "contexto", "covariables": cv, "agebs": len(uk), "hogares": len(yy), "varianzas": dict(zip(("estado", "municipio", "ageb"), va))}
    else:
        ok = ok0 & ~np.isnan(X).any(1)
        g = pd.factorize(upm[ok])[0]
        if g.max() + 1 < X.shape[1] + 10:
            alto("Hay muy pocas UPM para este modelo: usa menos variables en puente o más muestra.")
        W, yy = w[ok], y[ok]
        be, V, r, usa = _minimos(np.column_stack([np.ones(ok.sum()), X[ok]]), yy, W, g)
        u1, _ = _entre(r, g, W)
        ce = next((c for c in ("cve_ent", "entidad") if c in d), None)
        edo = pd.factorize(d.loc[ok, ce].astype(str))[0] if ce and d.loc[ok, ce].notna().all() else np.zeros(ok.sum(), int)
        x1, x2 = _grupos(edo, W * yy, W)
        vt, _ = _entre(yy - (x1 / x2)[edo], g, W)
        Zt = np.column_stack([np.ones(len(C)), C[nx].to_numpy(float)])[:, usa]
        e, v = Zt @ be, u1 + ((Zt @ V) * Zt).sum(1)
        acierto = float(np.sqrt(max(0, 1 - u1 / vt))) if vt > 0 else 0.0
        info = {"camino": "puente", "covariables": nx, "upm": int(g.max() + 1), "hogares": int(ok.sum()), "varianzas": {"entre_upm": u1}}
    if ajustar_a is not None:
        kk = next((c for c in ("cvegeo", "cve_mun", "cve_ent") if c in ajustar_a), None)
        if kk is None or "estimacion" not in ajustar_a:
            alto("ajustar_a debe tener estimacion y cvegeo o cve_ent, como la salida de estimar().")
        ka = ajustar_a[kk].astype(str)
        ka = ka.str.zfill(2 if ka.str.len().max() <= 2 else 5)
        z = C["cvegeo"].str[: len(ka.iloc[0])]
        s = ~np.isnan(e)
        viv = C["viviendas"].to_numpy(float)
        pro = pd.Series(e[s] * viv[s]).groupby(z[s].to_numpy()).sum() / pd.Series(viv[s]).groupby(z[s].to_numpy()).sum()
        e = e + z.map(pd.Series(ajustar_a["estimacion"].to_numpy(float), index=ka) - pro).fillna(0).to_numpy(float)
    solo = nt == 0
    if manzana:
        # Dentro de cada AGEB, las manzanas se separan según lo que distingue a los hogares de una misma UPM
        g = pd.Series(clave) if clave is not None else pd.Series(upm)
        ok = ok0 & ~np.isnan(X).any(1) & g.notna().to_numpy()
        g, W = pd.factorize(g[ok])[0], w[ok]
        sw = np.bincount(g, W)
        cen0 = lambda q: q - (np.bincount(g, W * q) / sw)[g]
        be, V, r, usa = _minimos(np.column_stack([cen0(q) for q in X[ok].T]), cen0(y[ok]), W, g)
        s2 = (r**2).sum() / (len(r) - g.max() - 1)
        M = censo.reset_index(drop=True)
        ma, viv = M["cvegeo"].str[:13], M["viviendas"].to_numpy(float)
        Zm = M[[nx[i] for i in usa]].to_numpy(float)
        s = ~np.isnan(Zm).any(1) & (viv > 0)
        i = pd.factorize(ma)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            sv = np.bincount(i[s], viv[s], i.max() + 1)
            dz = Zm - np.column_stack([np.bincount(i[s], Zm[s, j] * viv[s], i.max() + 1) / sv for j in range(Zm.shape[1])])[i]
        j = pd.Index(C["cvegeo"]).get_indexer(ma)
        toma = lambda q: np.where(j >= 0, np.asarray(q, float)[j], np.nan)
        e = np.where(s, toma(e) + dz @ be, np.nan)
        v = toma(v) + ((dz @ V) * dz).sum(1) + s2 / np.where(viv > 0, viv, np.nan)
        nt = np.where(j >= 0, nt[j], 0)
        solo = nt == 0
        vt = vt + np.average((dz[s] @ be) ** 2 + s2 / viv[s], weights=viv[s])
        C = M
    else:
        i = pd.Index(C["cvegeo"]).get_indexer(censo["cvegeo"])
        t = lambda q: np.where(i >= 0, np.asarray(q, float)[i], np.nan)
        e, v, nt = t(e), t(v), np.where(i >= 0, nt[i], 0)
        solo = nt == 0
        C = censo.reset_index(drop=True)
    e = np.clip(e, 0, 100) if pct else np.maximum(e, 0) if np.nanmin(y) >= 0 else e
    se, z = np.sqrt(v), stats.norm.ppf(1 - (1 - confianza) / 2)
    conf = np.sqrt(np.maximum(0, 1 - v / vt)) if vt > 0 else np.zeros(len(e))
    conf = np.where(solo, np.minimum(conf, acierto), conf)
    li, ls = e - z * se, e + z * se
    if pct:
        li, ls = np.maximum(li, 0), np.minimum(ls, 100)
    nada = np.isnan(e)
    with np.errstate(divide="ignore", invalid="ignore"):
        cvs = np.where(nada, np.nan, np.where(e == 0, np.inf, 100 * se / np.abs(e)))
    o = pd.DataFrame({"cvegeo": C["cvegeo"].to_numpy(), "cve_ent": C["cvegeo"].str[:2].to_numpy(), "cvegeo_mun": C["cvegeo"].str[:5].to_numpy(), "viviendas": C["viviendas"].to_numpy(), "estimacion": e,
                      "error_estandar": np.where(nada, np.nan, se), "cv": cvs, "li": np.where(nada, np.nan, li), "ls": np.where(nada, np.nan, ls), "n_muestra": nt,
                      "origen": np.where(nada, None, np.where(solo, "modelo", "encuesta y modelo")), "confiabilidad": np.round(conf, 2)})
    o["precision"] = pd.Categorical(np.where(nada, "sin dato", np.where(cvs < 15, "alta", np.where(cvs <= 30, "moderada", "baja"))), ["alta", "moderada", "baja", "sin dato"])
    o["uso"] = np.where(nada, "sin dato", np.where(conf >= .8, "publicable", np.where(conf >= .6, "con reserva", "no publicar")))
    o.attrs.update(acierto=acierto, modelo=info, porcentaje=pct)
    if info["camino"] == "contexto":
        avisar(mensajes, "✔", f"Modelo con {num(info['hogares'])} entrevistas en {num(info['agebs'])} AGEB y {len(info['covariables'])} variables del Censo.")
    else:
        avisar(mensajes, "✔", f"Modelo con {num(info['hogares'])} entrevistas en {num(info['upm'])} UPM y {len(info['covariables'])} preguntas que también están en el Censo.")
    avisar(mensajes, "ℹ" if acierto >= .6 else "!", f"Acierto esperado en AGEB sin entrevistas: {acierto:.2f}. " + ("Distingue bien unas de otras." if acierto >= .8 else "Útil para ubicar zonas, no para comparar dos AGEB cercanas."
           if acierto >= .6 else "No distingue bien unas de otras: esta variable depende de cosas que el Censo no mide."))
    u = o["uso"].value_counts()
    avisar(mensajes, "ℹ", f"{num(len(o))} {'manzanas' if manzana else 'AGEB'}: {num(u.get('publicable', 0))} publicables, {num(u.get('con reserva', 0))} con reserva y {num(u.get('no publicar', 0))} que no conviene publicar.")
    return o
