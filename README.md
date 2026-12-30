# paquetesMX

Encuestas, territorio, agua, elecciones, dinero público y mapas de México en Python

Una sola instalación trae diez paquetes, con las mismas funciones que en R.

| Paquete | Para qué |
|---|---|
| `encuestasMX` | Descargar 20 encuestas del INEGI, poner respuestas, estimar con error y comparar en el tiempo |
| `ensanutMX` | ENSANUT 2020 a 2025 con nombres claros |
| `hwiseMX` | Escala HWISE, inseguridad hídrica y sus mapas |
| `contextoMX` | Datos y mapas por municipio y AGEB |
| `eleccionesMX` | Resultados electorales por municipio, 1991 a 2024 |
| `cuentapublicaMX` | Auditorías de la ASF, gasto de estados y municipios y presupuesto federal |
| `territorioMX` | Corregir nombres y claves de estados y municipios |
| `graficasMX` | Editor de gráficas en el navegador |
| `atajosMX` | SQL, Tableau y tableros de Shiny |
| `paperMX` | Tablas y figuras a Word en formato de artículo, imágenes a 300 dpi o más y mapas con cuadrícula |

## Instalar

En una celda de Jupyter:

```python
%pip install "paquetesMX[todo] @ git+https://github.com/MiguelMarRios/paquetesMX"
```

En el teléfono (Juno, Carnets) instala sin `[todo]`: lo que falte se pide sólo al usarlo.

## Empezar

```python
import encuestasMX as em
em.activar_sugerencias()          # Tab sugiere encuestas, tablas, preguntas y respuestas

d = em.leer_encuesta("endutih", 2025, "usuarios", codificar=True)
em.consultar_diccionario(d, "internet")
s = em.disenar(d)
em.estimar(s, "p7_1", por="cve_ent")
em.estimar(s.filtrar("edad >= 60"), "p7_1", por="sexo")
```

El cuaderno `empieza_aqui.ipynb` trae un ejemplo de cada paquete.

## Por AGEB y por manzana

```python
import contextoMX as cx, ensanutMX as en

s = em.disenar(en.agregar_hwise(en.apilar_ensanut(range(2021, 2025))))      # todo el país
e = em.estimar_local(s, "internet", cx.censo_local("CDMX", "Iztapalapa", nivel="manzana"))
e["uso"].value_counts()                                                      # publicable, con reserva o no publicar
cx.mapa_local(e, titulo="Hogares con internet", paleta="agua")
```

Con otras encuestas, `puente={"pct_viv_internet": lambda d: d["p4_4"] == "Sí", ...}` dice qué preguntas están también en el Censo.

## Del análisis al artículo

```python
import paperMX as pp

t1 = pp.tabla_descriptivos(s, ["edad", "p7_1"], por="sexo", titulo="Características de la muestra")
t2 = pp.tabla_estimaciones(em.estimar(s, "p7_1", por="sexo"), titulo="Uso de internet por sexo")
t3 = pp.tabla_modelos({"Modelo 1": m1, "Modelo 2": m2}, titulo="Factores asociados")   # de statsmodels
mapa = pp.con_cuadricula(cx.mapa_rapido("pct_viv_agua_entubada", estado="Edomex"), titulos=False)

pp.en_word(t1, t2, t3, pp.figura(mapa, "Viviendas con agua entubada"), archivo="resultados.docx")
pp.guardar_figura(mapa, "figura1", ["tiff", "pdf"], ancho="columna", dpi=600)
```

`pp.idioma("en")` cambia encabezados y notas al inglés.

## Diferencias con R

- `tabla_descriptivos()` no da valor p cuando recibe un diseño de encuesta; `exportar_paper.R` sí.

- `d.attrs["encuestasMX"]` guarda de qué encuesta es la tabla. Sobrevive a filtrar y agregar columnas; después de un `merge` de pandas, revísala o usa `marcar_encuesta()`.
- `ajustar_sem()` acepta un solo grupo y no lleva covariables observadas. Para eso está la versión de R.
- El teclado (`teclado.html`) escribe código de R. En Python lo sustituyen las sugerencias con Tab.
- Las descargas se guardan en tu computadora. Cambia la carpeta con `em.opciones["carpeta"] = "ruta"`.

## Pruebas

`pytest` compara con los resultados de R. `PAQUETESMX_VALIDAR=true pytest` descarga los microdatos y comprueba cifras publicadas por el INEGI y el INSP.

Los microdatos son del INEGI y del INSP; respeta sus condiciones de uso y no los publiques.

## Crédito

Hecho por Miguel Ángel Martínez Ríos ([ORCID 0000-0002-6101-4663](https://orcid.org/0000-0002-6101-4663)).

- **Puedes usarlo, adaptarlo y compartirlo**, también en trabajo pagado, con la licencia [AGPL-3](LICENSE.md): conserva el crédito del autor y, si distribuyes una herramienta hecha con este código o la ofreces por internet, publica su código con la misma licencia.
- **Productos cerrados:** si no quieres publicar tu código, escribe a p42538@correo.uia.mx para acordar una licencia comercial.
- **Los nombres y los logos** no van incluidos en la licencia: no los uses para tu propio producto ni para sugerir respaldo.
- **Los datos** son de las instituciones que los produjeron. Dales crédito también.

Si lo usas en un artículo, reporte, mapa, clase o nota, cítalo así:

> Martínez Ríos, M. Á. (2026). *paquetesMX: Encuestas, territorio, agua, elecciones, dinero público y mapas de México en Python* (versión 0.5.3). https://github.com/MiguelMarRios/paquetesMX

Cita también a la institución que produjo los datos.
