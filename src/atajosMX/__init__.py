"""Atajos para SQL (DuckDB), Tableau y tableros de Shiny.

    import atajosMX as at
    at.encuesta_a_sql("endutih", 2025, "usuarios")
    at.sql("SELECT cve_ent, pct(p7_1 = 'Sí', fac_per) AS usa_internet FROM endutih_2025_usuarios GROUP BY 1")
"""
import json
import re
import shutil
from pathlib import Path

import pandas as pd

import encuestasMX as em
from encuestasMX import _base as b
from territorioMX._comun import ErrorMx, alto, avisar, como_lista, necesita, num, tabla, ver, y_lista

__version__ = "0.5.3"
__all__ = ["conexion", "tabla_a_sql", "encuesta_a_sql", "archivo_a_sql", "sql", "ver_sql", "buscar_sql", "cerrar_sql", "estimar_todo", "para_tableau", "tablero", "ErrorMx"]
_con = {"c": None}


# --- SQL -----------------------------------------------------------------------------------

def conexion(archivo="mis_encuestas.duckdb"):
    """La base de datos: un solo archivo en tu carpeta de trabajo."""
    necesita("duckdb")
    import duckdb
    if _con["c"] is None:
        c = _con["c"] = duckdb.connect(archivo)
        # Tres funciones que SQL no trae y que las encuestas necesitan a cada rato
        c.execute("CREATE OR REPLACE MACRO pct(condicion, factor) AS 100 * sum(CASE WHEN condicion THEN factor ELSE 0 END) / sum(CASE WHEN condicion IS NOT NULL THEN factor END)")
        c.execute("CREATE OR REPLACE MACRO media(valor, factor) AS sum(valor * factor) / sum(CASE WHEN valor IS NOT NULL THEN factor END)")
        c.execute("CREATE OR REPLACE MACRO personas(condicion, factor) AS sum(CASE WHEN condicion THEN factor ELSE 0 END)")
        c.execute("CREATE TABLE IF NOT EXISTS diccionario (tabla VARCHAR, variable VARCHAR, descripcion VARCHAR)")
    return _con["c"]


def cerrar_sql():
    if _con["c"] is not None:
        _con["c"].close()
        _con["c"] = None


def _id(n):
    return '"' + str(n).replace('"', '""') + '"'


def tabla_a_sql(datos, nombre):
    """Mete una tabla de pandas a la base, con su diccionario si lo tiene."""
    c = conexion()
    d = pd.DataFrame({k: datos[k].astype(object).where(datos[k].notna(), None) if isinstance(datos[k].dtype, pd.CategoricalDtype) else datos[k] for k in datos.columns if k != "geometry"})
    d = d.copy()
    for k in d.columns:
        if d[k].dtype == object:
            d[k] = d[k].astype("string")
    c.register("_entra", d)
    c.execute(f"CREATE OR REPLACE TABLE {_id(nombre)} AS SELECT * FROM _entra")
    c.unregister("_entra")
    c.execute("DELETE FROM diccionario WHERE tabla = ?", [nombre])
    dic = b.dic_de(datos, False)
    if dic is not None:
        v = dic["variables"]
        v = pd.DataFrame({"tabla": nombre, "variable": v["variable"].astype(str), "descripcion": v["descripcion"].astype(str)})[v["variable"].isin(datos.columns).to_numpy()]
        c.register("_dic", v)
        c.execute("INSERT INTO diccionario SELECT * FROM _dic")
        c.unregister("_dic")
    avisar(True, "✔", f"Lista la tabla {nombre}: {num(len(d))} renglones y {d.shape[1]} columnas.")
    return nombre


def encuesta_a_sql(encuesta, edicion, tabla, trimestre=None, nombre=None):
    """Descarga una encuesta y la mete a la base, ya con sus respuestas y con el factor como número."""
    d = em.leer_encuesta(encuesta, edicion, tabla, trimestre=trimestre, codificar=True, mensajes=False)
    for v in d.columns:
        if re.match("(fac|factor|ponde)(_|$)|factor", v):
            d[v] = b.numeros(d[v])
    return tabla_a_sql(d, nombre or "_".join(map(str, [encuesta.lower(), edicion, *([f"t{trimestre}"] if trimestre else []), tabla.lower()])))


def archivo_a_sql(archivo, nombre=None):
    """Mete un CSV o Parquet de cualquier tamaño, sin cargarlo en la memoria de Python."""
    p = Path(archivo)
    if not p.exists():
        alto(f"No existe {archivo}.")
    nombre = re.sub(r"\W+", "_", nombre or p.stem)
    lector = "read_parquet" if p.suffix.lower() == ".parquet" else "read_csv_auto"
    ruta = str(p.resolve()).replace("'", "''")
    conexion().execute(f"CREATE OR REPLACE TABLE {_id(nombre)} AS SELECT * FROM {lector}('{ruta}')")
    avisar(True, "✔", f"Lista la tabla {nombre}: {num(sql(f'SELECT count(*) AS n FROM {_id(nombre)}')['n'][0])} renglones.")
    return nombre


def sql(consulta):
    """Corre una consulta y devuelve una tabla de pandas. Los porcentajes de SQL no traen margen de error."""
    r = conexion().execute(consulta)
    return r.df() if re.match(r"\s*(select|with|describe|show|summarize|from|explain)\b", consulta, re.I) else None


def ver_sql():
    """Qué tablas hay en la base."""
    return sql("SELECT table_name AS tabla, estimated_size AS renglones, column_count AS columnas FROM duckdb_tables() WHERE table_name <> 'diccionario' ORDER BY 1")


def buscar_sql(palabra):
    """En qué tabla y columna está un tema, con o sin acentos."""
    return conexion().execute("SELECT * FROM diccionario WHERE strip_accents(lower(descripcion || ' ' || variable)) LIKE '%' || strip_accents(lower(?)) || '%'", [palabra]).df()


# --- Estimaciones que usan Tableau y Shiny ---------------------------------------------------

def estimar_todo(datos, preguntas, por=None):
    """Varias preguntas, para todo el país y por cada corte, con intervalo y precisión."""
    preguntas, por = como_lista(preguntas), como_lista(por)
    f = [v for v in preguntas + por if v not in datos.columns]
    if f:
        alto(f"No están en la tabla: {y_lista(f)}.")
    dic = b.dic_de(datos, False)
    t = dict(zip(dic["variables"]["variable"], dic["variables"]["descripcion"])) if dic else {}
    s = em.disenar(datos, mensajes=False)
    p = []
    for q in preguntas:
        print(f"Calculando {q}...")
        for g in [None, *por]:
            r = em.estimar(s, q, por=g, mensajes=False)
            r["respuesta"] = r["respuesta"].astype(str) if "respuesta" in r else "Valor"
            pc = r["respuesta"].iloc[0] != "Valor"
            p.append(pd.DataFrame({"pregunta": q, "titulo": str(t.get(q, q)), "corte": g or "nacional", "grupo": "Nacional" if g is None else r[g].astype(str), "respuesta": r["respuesta"], "estimacion": r["estimacion"],
                                   "li": r["li"].clip(lower=0) if pc else r["li"], "ls": r["ls"].clip(upper=100) if pc else r["ls"], "cv": r["cv"], "muestra": r["n_muestra"], "precision": r["precision"].astype(str)}))
    r = pd.concat(p, ignore_index=True)
    e = r["corte"].isin(["cve_ent", "ent", "entidad"])
    r["cve_ent"] = [str(int(float(g))).zfill(2) if x and re.fullmatch(r"\d+(\.0)?", g) else None for g, x in zip(r["grupo"], e)]
    x = ver("territorioMX", "estados")
    nom = {**dict(zip(x["cve_ent"], x["nombre_estado"])), "15": "Estado de México"}
    r["grupo"] = [nom.get(k, g) if k else g for g, k in zip(r["grupo"], r["cve_ent"])]
    r.attrs = {"titulos": {v: str(t.get(v, v)) for v in preguntas + por}, "fuente": ("INSP, " if b.marca(datos)["encuesta"] == "ensanut" else "INEGI, ") + b.etiqueta_encuesta(b.marca(datos))}
    return r


def _estados():
    g = tabla("hwiseMX", "estados_mx")[["cve_ent", "nombre_estado", "geometry"]]
    g["nombre_estado"] = g["nombre_estado"].where(g["cve_ent"] != "15", "Estado de México")
    return g


def para_tableau(datos, preguntas, por="cve_ent", carpeta="para_tableau"):
    """Deja en una carpeta las estimaciones con sus errores (CSV) y el mapa de estados (GeoJSON)."""
    c = Path(carpeta)
    c.mkdir(parents=True, exist_ok=True)
    r = estimar_todo(datos, preguntas, por).rename(columns={"grupo": "Grupo"})
    # utf-8-sig: con esa marca, Tableau y Excel leen bien los acentos
    r.to_csv(c / "estimaciones.csv", index=False, encoding="utf-8-sig")
    mapa = r["cve_ent"].notna().any()
    if mapa:
        g = _estados().rename(columns={"nombre_estado": "Grupo"})
        (c / "estados.geojson").write_text(g.to_json(drop_id=True), encoding="utf-8")
    avisar(True, "✔", f"Listo en {c.resolve()}. En Tableau: abre estimaciones.csv" + (", agrega estados.geojson como otro origen y relaciónalos por Grupo." if mapa else "."))
    return r


def tablero(datos, preguntas, por="cve_ent", titulo="Tablero", carpeta="tablero"):
    """Arma un tablero de Shiny. La carpeta se puede publicar: lleva sólo resultados, no microdatos."""
    c = Path(carpeta)
    c.mkdir(parents=True, exist_ok=True)
    r = estimar_todo(datos, preguntas, por)
    r.to_csv(c / "resultados.csv", index=False, encoding="utf-8")
    mapa = bool(r["cve_ent"].notna().any())
    if mapa:
        g = _estados().to_crs(6372)
        g["geometry"] = g.geometry.simplify(2500)
        partes = [[k, [[[round(x), round(y)] for x, y in p.exterior.coords] for p in getattr(z, "geoms", [z]) if p.area > 5e7]] for k, z in zip(g["cve_ent"], g.geometry)]
        (c / "estados.json").write_text(json.dumps(partes), encoding="utf-8")
    (c / "ajustes.json").write_text(json.dumps({"titulo": titulo, "titulos": r.attrs["titulos"], "fuente": r.attrs["fuente"], "mapa": mapa}, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(Path(__file__).parent / "app_tablero.py", c / "app.py")
    (c / "requirements.txt").write_text("shiny\npandas\nmatplotlib\n", encoding="utf-8")
    avisar(True, "✔", f"Tablero listo en {c.resolve()}. Para abrirlo, en la terminal: shiny run --launch-browser \"{c / 'app.py'}\"")
    return c
