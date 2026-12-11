# -*- coding: utf-8 -*-
"""
Prototipo: búsqueda exacta del frente de Pareto (Z, HHI) de árboles de
segmentación de depósitos a plazo, con DATOS DE JUGUETE.

Entradas (dos CSV independientes, como en el modelo real)
--------------------------------------------------------
- df_vencidos: depósitos ya vencidos y preprocesados (exclusiones, etc. ya
  aplicadas fuera de este script). Una fila por acuerdo:
    CSB, Sub_acuerdo, Acuerdo, perInicio, Saldo_inicio, perVencimiento,
    Fijo_Variable, Sector, tipoPlazo, tipoSaldo, tipoRemuneracion,
    Saldo_final, TDRR      (TDRR = 1 - Saldo_final / Saldo_inicio; admite
                            reembolsos parciales)
  De aquí sale la salida del modelo y la métrica Z.
- df_vivos: stock vivo a FECHA_HHI (conjunto de "test" para el HHI):
    CSB, Acuerdo, Sub_acuerdo, perInicio, Saldo_acreedor, Fijo_Variable,
    Sector, tipoPlazo, tipoSaldo, tipoRemuneracion

Estructura del script
---------------------
1. Configuración.
2. Generación de los dos CSV de juguete (solo para probar; con datos reales
   se pone GENERAR_JUGUETE = False y se apuntan las rutas a vuestros CSV).
3. Representación de un árbol de segmentación y asignación de "grupo".
4. Lectura, salida del modelo (CSB, grupo, perInicio, Saldo_final,
   Saldo_inicial, TDRR) y métricas Z y HHI calculadas directamente.
5. Programación dinámica: frente de Pareto exacto por caja.
6. Árbol actual como referencia, verificación y resumen.

Ideas clave del algoritmo
-------------------------
- La raíz es fija: Fijo/Variable x Sector (10 raíces).
- Bajo cada raíz, un "nodo" es una combinación parcial de valores de las
  variables libres (tipoPlazo, tipoSaldo, tipoRemuneracion). Hay 4*4*3 = 48
  nodos por raíz (cada variable: fijada a uno de sus valores o sin fijar).
- En cada nodo hay dos opciones: dejarlo como hoja (un segmento) o partirlo
  por una variable libre aún no usada, por TODOS sus valores. El subárbol
  óptimo de cada hijo no depende de lo que pase fuera del nodo, porque Z y
  HHI son SUMAS por hoja:
      Z   = sum_hojas  Saldo_inicial de las cohortes con Saldo_final = 0
            (con Z_PONDERADA = False: nº de cohortes con Saldo_final = 0)
      Para comparar cajas se informa Z / Saldo_inicio total de la caja; como
      ese denominador es constante en cada caja, optimizar Z o el ratio es lo mismo.
      HHI = sum_hojas (100 * saldo_vivo_hoja / saldo_vivo_total_caja)^2
  Por eso basta con guardar, por nodo, su frente de Pareto (Z, HHI) y
  combinar frentes de hijos (suma de Minkowski + filtro de dominados).
- La partición solo se permite si los hijos difieren en TDRR
  (Mann-Whitney por pares + corrección de Holm, alpha configurable).
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================
DIR_DATOS = Path(__file__).resolve().parent / "datos_juguete"
RUTA_VENCIDOS = DIR_DATOS / "df_vencidos.csv"
RUTA_VIVOS = DIR_DATOS / "df_vivos.csv"
GENERAR_JUGUETE = True           # False con datos reales

FECHA_ANALISIS = 202512          # fecha de análisis de los vencidos (solo se usa para generar el juguete y para un aviso)
FECHA_HHI = 202509               # fecha del stock vivo
Z_PONDERADA = True               # Z = saldo inicial de las cohortes con Saldo_final 0 (False: nº de cohortes)
UMBRAL_SALDO_INICIAL = 1000      # cohortes con Saldo_inicial < umbral no cuentan en Z ni en el test (None = sin umbral)
USAR_TEST = True                 # exigir que los hijos de cada partición difieran en TDRR
ALPHA = 0.05
MIN_COHORTES_TEST = 5            # un hijo con menos cohortes válidas impide la partición
HHI_MAX = 2500
SEMILLA = 42

COL_FV = "Fijo_Variable"
VALORES_FV = ["F", "V"]
SECTORES = ["FINANCIERO", "MAYORISTA", "MINORISTA", "PYME_MAY", "PYME_MIN"]
VARS_LIBRES = {
    "tipoPlazo": ["12M", "24M", "36M"],
    "tipoSaldo": ["ALTO", "MEDIO", "BAJO"],
    "tipoRemuneracion": ["REM", "NOREM"],
}
VARS_TODAS = [COL_FV, "Sector"] + list(VARS_LIBRES)
MESES_PLAZO = {"12M": 12, "24M": 24, "36M": 36}  # solo para el juguete

# Cajas de juguete: CSB -> (nº de acuerdos vencidos, nº de acuerdos vivos)
CAJAS_JUGUETE = {198: (3500, 600), 2048: (10000, 1700), 3058: (25000, 4000)}


# Utilidades de periodos YYYYMM <-> índice mensual
def ym_a_idx(ym):
    ym = np.asarray(ym)
    return (ym // 100) * 12 + (ym % 100) - 1


def idx_a_ym(idx):
    idx = np.asarray(idx)
    return (idx // 12) * 100 + (idx % 12) + 1


# =============================================================================
# 2. DATOS DE JUGUETE (dos CSV independientes)
# =============================================================================
def _atributos(n, rng):
    """Variables de segmentación y saldo de apertura de n acuerdos sintéticos."""
    fv = rng.choice(VALORES_FV, n, p=[0.8, 0.2])
    sector = rng.choice(SECTORES, n, p=[0.08, 0.10, 0.55, 0.10, 0.17])
    es_min = sector == "MINORISTA"
    # 36M existe en todos los sectores; fuera de minorista es menos frecuente
    plazo = np.where(es_min,
                     rng.choice(["12M", "24M", "36M"], n, p=[0.50, 0.30, 0.20]),
                     rng.choice(["12M", "24M", "36M"], n, p=[0.55, 0.30, 0.15]))
    tsaldo = rng.choice(["ALTO", "MEDIO", "BAJO"], n, p=[0.15, 0.35, 0.50])
    rem = rng.choice(["REM", "NOREM"], n, p=[0.6, 0.4]).astype(object)
    rem[fv == "V"] = np.nan  # los variables no tienen REM/NOREM (tipo referenciado)
    media_log = pd.Series(tsaldo).map({"ALTO": np.log(150_000), "MEDIO": np.log(25_000),
                                       "BAJO": np.log(4_000)}).to_numpy().astype(float)
    media_log += np.where(np.isin(sector, ["FINANCIERO", "MAYORISTA"]), np.log(20), 0)
    saldo = np.round(rng.lognormal(media_log, 0.6), 2)
    return fv, sector, plazo, tsaldo, rem, saldo


def generar_vencidos(csb, n, rng):
    fv, sector, plazo, tsaldo, rem, saldo = _atributos(n, rng)
    meses = pd.Series(plazo).map(MESES_PLAZO).to_numpy()
    # inicio tal que el vencimiento sea <= FECHA_ANALISIS
    ini = ym_a_idx(201601) + (rng.random(n) * (ym_a_idx(FECHA_ANALISIS) - meses - ym_a_idx(201601) + 1)).astype(int)

    # Probabilidad de reembolso TOTAL anticipado (logística). Hay señal real en
    # sector, plazo y saldo; tipoRemuneracion solo influye en F-MINORISTA.
    es_min = sector == "MINORISTA"
    score = pd.Series(sector).map({"FINANCIERO": 0.3, "MAYORISTA": 0.0, "MINORISTA": -1.6,
                                   "PYME_MAY": -0.6, "PYME_MIN": -0.9}).to_numpy().astype(float)
    score += pd.Series(plazo).map({"12M": -0.5, "24M": 0.0, "36M": 0.6}).to_numpy()
    score += np.where(es_min, pd.Series(tsaldo).map({"ALTO": 0.8, "MEDIO": 0.2, "BAJO": -0.3}).to_numpy(), 0)
    score += np.where(es_min & (fv == "F") & (rem == "NOREM"), 0.7, 0)
    score += np.where(fv == "V", 0.4, 0)
    score += rng.normal(0, 0.1)  # efecto caja
    p_total = 1 / (1 + np.exp(-score))

    total = rng.random(n) < p_total
    parcial = ~total & (rng.random(n) < 0.20)          # 20 % del resto: reembolso parcial
    fraccion_restante = np.where(total, 0.0, np.where(parcial, rng.uniform(0.2, 0.95, n), 1.0))
    saldo_final = np.round(saldo * fraccion_restante, 2)

    return pd.DataFrame({
        "CSB": csb,
        "Sub_acuerdo": rng.integers(1, 3, n),
        "Acuerdo": rng.choice(10**8, n, replace=False),
        "perInicio": idx_a_ym(ini),
        "Saldo_inicio": saldo,
        "perVencimiento": idx_a_ym(ini + meses),
        COL_FV: fv,
        "Sector": sector,
        "tipoPlazo": plazo,
        "tipoSaldo": tsaldo,
        "tipoRemuneracion": rem,
        "Saldo_final": saldo_final,
        "TDRR": 1 - saldo_final / saldo,
    })


def generar_vivos(csb, n, rng):
    """Stock vivo a FECHA_HHI, generado de forma independiente de los vencidos."""
    fv, sector, plazo, tsaldo, rem, saldo = _atributos(n, rng)
    meses = pd.Series(plazo).map(MESES_PLAZO).to_numpy()
    fecha = ym_a_idx(FECHA_HHI)
    ini = fecha - (rng.random(n) * meses).astype(int)   # vivo: fecha - meses < inicio <= fecha
    saldo = np.where(rng.random(n) < 0.10, np.round(saldo * rng.uniform(0.3, 0.95, n), 2), saldo)
    return pd.DataFrame({
        "CSB": csb,
        "Acuerdo": rng.choice(10**8, n, replace=False),
        "Sub_acuerdo": rng.integers(1, 3, n),
        "perInicio": idx_a_ym(ini),
        "Saldo_acreedor": saldo,
        COL_FV: fv,
        "Sector": sector,
        "tipoPlazo": plazo,
        "tipoSaldo": tsaldo,
        "tipoRemuneracion": rem,
    })


def escribir_csv_juguete():
    rng = np.random.default_rng(SEMILLA)
    DIR_DATOS.mkdir(exist_ok=True)
    venc = pd.concat([generar_vencidos(c, nv, rng) for c, (nv, _) in CAJAS_JUGUETE.items()], ignore_index=True)
    viv = pd.concat([generar_vivos(c, nvi, rng) for c, (_, nvi) in CAJAS_JUGUETE.items()], ignore_index=True)
    venc.to_csv(RUTA_VENCIDOS, index=False)
    viv.to_csv(RUTA_VIVOS, index=False)


# =============================================================================
# 3. ÁRBOLES DE SEGMENTACIÓN
# =============================================================================
# Una "segmentación" es un dict {(FV, Sector): subárbol}.
# Un subárbol es None (hoja) o una tupla (variable, {valor: subárbol}).
# El nombre del grupo es FV-SECTOR seguido de los valores en el orden del camino.

def etiqueta(val):
    """Una rama puede agrupar varios valores con una tupla, p.ej. ("24M", "36M").
    Solo se usa para describir el árbol actual; la optimización parte siempre por todos los valores."""
    return "+".join(val) if isinstance(val, tuple) else val


def mascara_cond(df, cond):
    """Máscara booleana de las filas que cumplen cond = {variable: valor o tupla de valores}."""
    m = np.ones(len(df), dtype=bool)
    for var, val in cond.items():
        m &= (df[var].isin(val) if isinstance(val, tuple) else df[var] == val).to_numpy()
    return m


def hojas(segmentacion):
    """Devuelve [(condiciones, nombre_grupo)] de todas las hojas."""
    salida = []

    def recorrer(sub, cond, nombre):
        if sub is None:
            salida.append((cond, nombre))
            return
        var, ramas = sub
        for val, hijo in ramas.items():
            recorrer(hijo, {**cond, var: val}, f"{nombre}-{etiqueta(val)}")

    for (fv, sec), sub in segmentacion.items():
        recorrer(sub, {COL_FV: fv, "Sector": sec}, f"{fv}-{sec}")
    return salida


def asignar_grupo(df, segmentacion):
    grupo = pd.Series(pd.NA, index=df.index, dtype="object")
    for cond, nombre in hojas(segmentacion):
        grupo[mascara_cond(df, cond)] = nombre
    assert grupo.notna().all(), "Hay depósitos sin segmento"
    return grupo


def imprimir_arbol(segmentacion, solo_partidas=True):
    """Imprime las raíces que se parten (las hojas-raíz se resumen en una línea)."""
    sin_partir = []

    def rec(sub, nivel):
        var, ramas = sub
        for val, hijo in ramas.items():
            print("    " * nivel + f"{var} = {etiqueta(val)}")
            if hijo is not None:
                rec(hijo, nivel + 1)

    for (fv, sec), sub in segmentacion.items():
        if sub is None:
            sin_partir.append(f"{fv}-{sec}")
        else:
            print(f"  {fv}-{sec}")
            rec(sub, 2)
    if sin_partir:
        print("  Sin partir: " + ", ".join(sin_partir))


# =============================================================================
# 4. LECTURA, SALIDA DEL MODELO Y MÉTRICAS CALCULADAS DIRECTAMENTE
# =============================================================================
def leer_datos():
    venc = pd.read_csv(RUTA_VENCIDOS)
    viv = pd.read_csv(RUTA_VIVOS)
    for nombre, df, cols in [("df_vencidos", venc, VARS_TODAS + ["CSB", "perInicio", "Saldo_inicio", "Saldo_final"]),
                             ("df_vivos", viv, VARS_TODAS + ["CSB", "Saldo_acreedor"])]:
        faltan = set(cols) - set(df.columns)
        assert not faltan, f"{nombre}: faltan columnas {faltan}"
        for var in VARS_TODAS:
            validos = VALORES_FV if var == COL_FV else SECTORES if var == "Sector" else VARS_LIBRES[var]
            raros = set(df[var].dropna().unique()) - set(validos)
            assert not raros, f"{nombre}.{var}: valores no previstos {raros}"
            # tipoRemuneracion: obligatorio en F y vacío en V; el resto, siempre informado
            debe_estar = (df[COL_FV] == "F") if var == "tipoRemuneracion" else pd.Series(True, index=df.index)
            assert df.loc[debe_estar, var].notna().all(), f"{nombre}.{var}: nulos donde no debería"
            if var == "tipoRemuneracion":
                assert df.loc[~debe_estar, var].isna().all(), f"{nombre}: hay V con tipoRemuneracion informado"
    if (venc["perVencimiento"] > FECHA_ANALISIS).any():
        print(f"AVISO: hay vencidos con perVencimiento > {FECHA_ANALISIS}")
    return venc, viv


def salida_modelo(venc, segmentacion):
    """Salida del modelo: (CSB, grupo, perInicio, Saldo_final, Saldo_inicial, TDRR)."""
    v = venc.assign(grupo=asignar_grupo(venc, segmentacion))
    out = (v.groupby(["CSB", "grupo", "perInicio"], as_index=False)
             .agg(Saldo_final=("Saldo_final", "sum"), Saldo_inicial=("Saldo_inicio", "sum")))
    out["TDRR"] = 1 - out["Saldo_final"] / out["Saldo_inicial"]
    return out


def z_cohortes(saldo_inicial, saldo_final):
    """Z de un conjunto de cohortes (ya filtradas por umbral). La usan la DP y el cálculo directo."""
    ceros = saldo_final == 0
    return float(saldo_inicial[ceros].sum()) if Z_PONDERADA else int(ceros.sum())


def calcular_Z(salida):
    s = salida
    if UMBRAL_SALDO_INICIAL is not None:
        s = s[s["Saldo_inicial"] >= UMBRAL_SALDO_INICIAL]
    return z_cohortes(s["Saldo_inicial"], s["Saldo_final"])


def n_cohortes_cero(salida):
    """Nº de filas de salida con Saldo_final 0 (la Z antigua), solo informativo."""
    s = salida
    if UMBRAL_SALDO_INICIAL is not None:
        s = s[s["Saldo_inicial"] >= UMBRAL_SALDO_INICIAL]
    return int((s["Saldo_final"] == 0).sum())


def calcular_HHI(viv, segmentacion):
    v = viv.assign(grupo=asignar_grupo(viv, segmentacion))
    cuotas = v.groupby("grupo")["Saldo_acreedor"].sum() / v["Saldo_acreedor"].sum()
    return float(((100 * cuotas) ** 2).sum())


# =============================================================================
# 5. PROGRAMACIÓN DINÁMICA
# =============================================================================
def preagregar(venc, viv):
    """Se hace UNA vez por caja: cohortes a nivel 5 variables x perInicio (de df_vencidos)
    y stock vivo a nivel 5 variables (de df_vivos)."""
    # dropna=False: tipoRemuneracion es NaN en los V y no deben perderse al agrupar
    cohortes = (venc.groupby(VARS_TODAS + ["perInicio"], as_index=False, dropna=False)
                    .agg(Si=("Saldo_inicio", "sum"), Sf=("Saldo_final", "sum")))
    stock = viv.groupby(VARS_TODAS, as_index=False, dropna=False)["Saldo_acreedor"].sum()
    return cohortes, stock


def filtro_pareto(puntos, hhi_max=HHI_MAX):
    """puntos = [(Z, HHI, árbol)]. Devuelve los no dominados (menor Z y menor HHI es mejor).
    Poda los que ya superan hhi_max: el HHI solo puede crecer al sumar más raíces."""
    puntos = sorted((p for p in puntos if p[1] <= hhi_max + 1e-9), key=lambda p: (p[0], p[1]))
    frente, mejor_hhi = [], np.inf
    for p in puntos:
        if p[1] < mejor_hhi - 1e-9:
            frente.append(p)
            mejor_hhi = p[1]
    return frente


def suma_frentes(frente_a, frente_b, unir):
    """Suma de Minkowski de dos frentes + filtro. unir(árbol_a, árbol_b) combina las etiquetas."""
    return filtro_pareto([(za + zb, ha + hb, unir(ta, tb))
                          for za, ha, ta in frente_a for zb, hb, tb in frente_b])


def holm_todos_significativos(pvalores, alpha):
    """True si, con Holm, se rechazan TODAS las hipótesis nulas (todos los pares difieren)."""
    p = sorted(pvalores)
    m = len(p)
    return all(pk <= alpha / (m - k) for k, pk in enumerate(p))


def test_particion(muestras):
    """muestras = lista de arrays de TDRR por cohorte, uno por hijo (ya sin hijos vacíos)."""
    if len(muestras) < 2:
        return False  # partir en un único hijo no segmenta nada
    if any(len(m) < MIN_COHORTES_TEST for m in muestras):
        return False
    pvals = []
    for a, b in combinations(muestras, 2):
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue
        pvals.append(1.0 if np.isnan(p) else p)
    return holm_todos_significativos(pvals, ALPHA)


class OptimizadorCaja:
    def __init__(self, cohortes, stock):
        self.coh = cohortes
        self.stock = stock
        self.saldo_total = stock["Saldo_acreedor"].sum()
        self.memo = {}

    def _filtrar(self, df, cond):
        return df[mascara_cond(df, cond)]

    def datos_nodo(self, cond):
        """Z y contribución al HHI si el nodo fuera hoja, y TDRR de sus cohortes válidas."""
        c = self._filtrar(self.coh, cond).groupby("perInicio")[["Si", "Sf"]].sum()
        if UMBRAL_SALDO_INICIAL is not None:
            c = c[c["Si"] >= UMBRAL_SALDO_INICIAL]
        z = z_cohortes(c["Si"], c["Sf"])
        saldo = self._filtrar(self.stock, cond)["Saldo_acreedor"].sum()
        hhi = (100 * saldo / self.saldo_total) ** 2
        tdrr = (1 - c["Sf"] / c["Si"]).to_numpy()
        vacio = len(c) == 0 and saldo == 0
        return z, hhi, tdrr, vacio

    def frente(self, cond):
        """Frente de Pareto [(Z, HHI, subárbol)] del nodo definido por cond (dict)."""
        clave = tuple(sorted(cond.items()))
        if clave in self.memo:
            return self.memo[clave]

        z, hhi, _, _ = self.datos_nodo(cond)
        candidatos = [(z, hhi, None)]  # opción 1: hoja

        for var, valores in VARS_LIBRES.items():  # opción 2: partir por una variable libre
            if var in cond:
                continue
            hijos = []
            for val in valores:
                cond_h = {**cond, var: val}
                _, _, tdrr_h, vacio = self.datos_nodo(cond_h)
                # Ramas sin ningún depósito se ignoran. Así, en las raíces V los hijos REM y
                # NOREM están vacíos (tipoRemuneracion es NaN) y la partición se descarta sola.
                if not vacio:
                    hijos.append((val, cond_h, tdrr_h))
            if len(hijos) < 2:
                continue
            if USAR_TEST and not test_particion([t for _, _, t in hijos]):
                continue
            # Combinar los frentes de los hijos
            comb = [(0, 0.0, {})]
            for val, cond_h, _ in hijos:
                comb = suma_frentes(comb, self.frente(cond_h),
                                    lambda ramas, sub, val=val: {**ramas, val: sub})
            candidatos += [(zc, hc, (var, ramas)) for zc, hc, ramas in comb]

        resultado = filtro_pareto(candidatos)
        self.memo[clave] = resultado
        return resultado

    def optimizar(self):
        """Frente global: suma de los frentes de las 10 raíces."""
        total = [(0, 0.0, {})]
        for fv in VALORES_FV:
            for sec in SECTORES:
                f = self.frente({COL_FV: fv, "Sector": sec})
                total = suma_frentes(total, f, lambda seg, sub, k=(fv, sec): {**seg, k: sub})
        return total  # ya filtrado por HHI <= HHI_MAX


# =============================================================================
# 6. ÁRBOL ACTUAL, VERIFICACIÓN Y RESUMEN
# =============================================================================
def arbol_actual():
    """Árbol vigente. Fuera de minorista se parte en 12M (<= 12 meses) y >12M;
    aquí la rama >12M se representa con la tupla ("24M", "36M")."""
    plazos = {p: None for p in VARS_LIBRES["tipoPlazo"]}
    saldos = lambda sub: ("tipoSaldo", {s: sub for s in VARS_LIBRES["tipoSaldo"]})
    seg = {}
    for fv in VALORES_FV:
        for sec in SECTORES:
            if sec != "MINORISTA":
                seg[(fv, sec)] = ("tipoPlazo", {"12M": None, ("24M", "36M"): None})
            elif fv == "F":
                seg[(fv, sec)] = ("tipoPlazo", {
                    "12M": saldos(("tipoRemuneracion", {"REM": None, "NOREM": None})),
                    "24M": saldos(None),
                    "36M": saldos(None),
                })
            else:
                seg[(fv, sec)] = ("tipoPlazo", dict(plazos))
    return seg


def cumple_test(seg, opt):
    """¿Pasan el test todas las particiones de un árbol dado? (para el árbol actual)."""
    fallos = []

    def rec(sub, cond, nombre):
        if sub is None:
            return
        var, ramas = sub
        muestras = []
        for val in ramas:
            _, _, t, vacio = opt.datos_nodo({**cond, var: val})
            if not vacio:
                muestras.append(t)
        if not test_particion(muestras):
            fallos.append(f"{nombre} por {var}")
        for val, hijo in ramas.items():
            rec(hijo, {**cond, var: val}, f"{nombre}-{val}")

    for (fv, sec), sub in seg.items():
        rec(sub, {COL_FV: fv, "Sector": sec}, f"{fv}-{sec}")
    return fallos


def main():
    if GENERAR_JUGUETE:
        escribir_csv_juguete()
    df_vencidos, df_vivos = leer_datos()
    actual = arbol_actual()

    print("df_vencidos (cabeza):")
    print(df_vencidos.head().to_string(index=False))
    print("\ndf_vivos (cabeza):")
    print(df_vivos.head().to_string(index=False))
    salida_actual = salida_modelo(df_vencidos, actual)
    print("\nSalida del modelo con el árbol actual (cabeza):")
    print(salida_actual.head().to_string(index=False))

    for csb in sorted(df_vencidos["CSB"].unique()):
        venc = df_vencidos[df_vencidos["CSB"] == csb]
        viv = df_vivos[df_vivos["CSB"] == csb]
        opt = OptimizadorCaja(*preagregar(venc, viv))
        sal = salida_actual[salida_actual["CSB"] == csb]

        z_act, h_act = calcular_Z(sal), calcular_HHI(viv, actual)
        base_z = venc["Saldo_inicio"].sum() if Z_PONDERADA else 1   # denominador del ratio
        fmt_z = (lambda z: f"{100 * z / base_z:.2f} %") if Z_PONDERADA else str
        fallos = cumple_test(actual, opt)
        print("\n" + "=" * 78)
        print(f"CSB {csb}: {len(venc)} acuerdos vencidos, {len(viv)} vivos a {FECHA_HHI}")
        print(f"Árbol actual: Z = {fmt_z(z_act)}, cohortes a 0 = {n_cohortes_cero(sal)}, "
              f"HHI = {h_act:.0f}, {len(hojas(actual))} segmentos, {len(sal)} filas de salida")
        print(f"  Particiones del árbol actual que NO pasan el test: {len(fallos)}"
              + (f" (p.ej. {', '.join(fallos[:4])})" if fallos else ""))

        frente = opt.optimizar()
        print(f"Frente de Pareto óptimo (HHI <= {HHI_MAX}, test={'sí' if USAR_TEST else 'no'}): "
              f"{len(frente)} soluciones; nodos evaluados: {len(opt.memo)}")
        if not frente:
            print("  Ninguna segmentación admisible cumple HHI <= 2500.")
            continue

        # Verificación: recalcular Z y HHI desde df_vencidos y df_vivos para cada solución
        print(f"  {'Z':>8} {'cohortes a 0':>13} {'HHI':>8} {'segmentos':>10}   domina al actual")
        for z, h, seg in frente:
            sal_seg = salida_modelo(venc, seg)
            z2, h2 = calcular_Z(sal_seg), calcular_HHI(viv, seg)
            assert np.isclose(z, z2, rtol=1e-9, atol=1e-6) and abs(h - h2) < 1e-6, (z, z2, h, h2)
            domina = z <= z_act and h <= h_act and (z < z_act or h < h_act)
            print(f"  {fmt_z(z):>8} {n_cohortes_cero(sal_seg):>13} {h:>8.0f} {len(hojas(seg)):>10}   "
                  f"{'sí' if domina else ''}")
        print("  Verificación OK: la DP coincide con el cálculo directo sobre la salida del modelo.")

        z, h, seg = frente[0]
        print(f"\n  Solución de mínimo Z (Z = {fmt_z(z)}, HHI = {h:.0f}):")
        imprimir_arbol(seg)


if __name__ == "__main__":
    main()
