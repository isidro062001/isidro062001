# -*- coding: utf-8 -*-
"""
Agrupación de cajas: elegir K árboles de segmentación (K = 3) y asignar cada caja a uno,
de forma que todas las cajas de un grupo usen el mismo árbol.

Se apoya en segmentacion_optima_juguete.py (mismo directorio) para leer los datos, la DP por caja
y el test. Pasos:

1. DP por caja en modo penalización (el test se hace caja a caja): frente (Z, HHI, P) y Z_min(c),
   la menor Z que la caja consigue sola con HHI <= 2500 y P <= P_MAX.
2. Candidatos: los árboles de los frentes de todas las cajas (completos o reducidos, ver
   CANDIDATOS), el árbol sin partir y el árbol actual.
3. Evaluación cruzada de cada candidato t en cada caja c: Z(t, c), HHI(t, c) y P(t, c).
   Un árbol es la unión de 10 subárboles, uno por raíz, y las tres métricas son sumas por raíz:
   cada subárbol distinto se evalúa una vez por caja y cada candidato es la suma de 10 consultas.
4. Pérdida: L(t, c) = Z(t, c) - Z_min(c), en % del saldo inicial de la caja (o en euros).
   L = infinito si HHI(t, c) > 2500 o P(t, c) > P_MAX: el árbol no es admisible en esa caja.
5. Poda: se descartan los candidatos dominados en todas las cajas a la vez (ver podar_dominados).
6. p-centro exacto con programación lineal entera (scipy.optimize.milp, HiGHS), en tres etapas:
     a) minimizar la peor pérdida L* = max_c L(t(c), c), con como mucho K árboles;
     b) con la peor pérdida fijada en L*, minimizar la suma de P (particiones que no pasan);
     c) con L* y esa suma de P fijadas, minimizar la suma de pérdidas.
"""

import time

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

import segmentacion_optima_juguete as seg_mod
from segmentacion_optima_juguete import (COL_FV, SECTORES, VALORES_FV, OptimizadorCaja, arbol_actual,
                                         calcular_HHI, calcular_Z, evaluar_test, hojas, imprimir_arbol,
                                         leer_datos, preagregar, salida_modelo)

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
K_GRUPOS = 3
PERDIDA_EN = "porcentaje"        # "porcentaje" (Z / saldo inicial de la caja) o "euros"
CANDIDATOS = "completo"          # "completo": todos los árboles de todos los frentes; "reducido": ver abajo
N_MEJORES_POR_P = 15             # solo "reducido": por caja y nivel de P, los N árboles de menor Z...
N_REPARTIDOS_POR_P = 10          # ...más N repartidos por el resto del frente
MILP_LIMITE_S = 600              # límite de tiempo de cada resolución del MILP (s)
K_COMPARAR = [1, 2, 3]           # nº de grupos con los que se compara la peor pérdida

seg_mod.MODO_TEST = "penalizacion"  # el test se hace caja a caja y penaliza, no veta
# Un árbol común impone particiones que en una caja pequeña dejan hijos con pocas cohortes. Para que
# la DP de cada caja y la evaluación cruzada usen la misma regla, aquí 'min_cohortes' cuenta como un
# fallo más (P + 1) en lugar de vetar. Si no, un árbol de otra caja podría dar menos Z que el "óptimo"
# de la propia caja y la pérdida saldría negativa.
seg_mod.MIN_COHORTES_VETO = False
# Por la misma razón, las fusiones se prueban siempre: si en una caja solo se probaran cuando falla
# la partición completa, un árbol de otra caja con una fusión quedaría fuera del espacio de búsqueda
# de la DP de esa caja y podría mejorar su Z_min.
seg_mod.FUSIONES_SOLO_SI_FALLA = False
P_MAX = seg_mod.P_MAX               # tope de P en la DP y en la admisibilidad cruzada
RAICES = [(fv, sec) for fv in VALORES_FV for sec in SECTORES]


# =============================================================================
# CANDIDATOS
# =============================================================================
def clave_sub(sub):
    """Representación canónica (hashable) de un subárbol, para quitar duplicados."""
    if sub is None:
        return None
    var, ramas = sub
    return (var, tuple(sorted(((repr(k), clave_sub(v)) for k, v in ramas.items()))))


def arbol_sin_partir():
    return {r: None for r in RAICES}


def seleccionar_candidatos(frente):
    """Modo "reducido": para cada nivel de P, los N_MEJORES_POR_P de menor Z y N_REPARTIDOS_POR_P
    repartidos por el resto del frente (más Z pero menos HHI: más opciones de cumplir HHI en otras cajas).
    Modo "completo": todo el frente."""
    if CANDIDATOS == "completo":
        return [s[3] for s in frente]
    elegidos = []
    for p in sorted({s[2] for s in frente}):
        nivel = [s for s in frente if s[2] == p]  # ya ordenado por Z creciente
        elegidos += nivel[:N_MEJORES_POR_P]
        resto = nivel[N_MEJORES_POR_P:]
        if resto:
            idx = np.unique(np.linspace(0, len(resto) - 1, min(N_REPARTIDOS_POR_P, len(resto))).round().astype(int))
            elegidos += [resto[i] for i in idx]
    return [s[3] for s in elegidos]


class Registro:
    """Candidatos como combinación de subárboles por raíz. filas[t][r] = índice del subárbol de la
    raíz r en el candidato t; subs[r] = lista de subárboles distintos de la raíz r."""

    def __init__(self):
        self.subs = [[] for _ in RAICES]
        self._idx = [{} for _ in RAICES]
        self._vistos = set()
        self.filas = []

    def anadir(self, seg):
        fila = []
        for r, raiz in enumerate(RAICES):
            k = clave_sub(seg[raiz])
            if k not in self._idx[r]:
                self._idx[r][k] = len(self.subs[r])
                self.subs[r].append(seg[raiz])
            fila.append(self._idx[r][k])
        fila = tuple(fila)
        if fila not in self._vistos:  # mismo árbol que otro candidato
            self._vistos.add(fila)
            self.filas.append(fila)

    def arbol(self, t):
        return {raiz: self.subs[r][i] for r, (raiz, i) in enumerate(zip(RAICES, self.filas[t]))}


# =============================================================================
# EVALUACIÓN CRUZADA
# =============================================================================
def evaluar_subarbol(sub, raiz, opt, cache_test):
    """(Z, HHI, P) de un subárbol con los datos de la caja de opt, sin pasar por la salida del modelo.
    P = particiones que no pasan el test en esta caja ('un_hijo' no cuenta: un segmento vacío en una
    caja es normal en un árbol común). 'min_cohortes' sí cuenta como fallo."""
    z = h = 0.0
    p = 0

    def rec(sub, cond):
        nonlocal z, h, p
        if sub is None:
            zn, hn, _, _ = opt.datos_nodo(cond)
            z += zn
            h += hn
            return
        var, ramas = sub
        clave = (tuple(sorted(cond.items())), var, tuple(ramas))
        if clave not in cache_test:
            muestras = []
            for g in ramas:
                _, _, m, vacio = opt.datos_nodo({**cond, var: g})
                if not vacio:
                    muestras.append(m)
            cache_test[clave] = evaluar_test(muestras)
        if cache_test[clave] not in ("pasa", "un_hijo"):
            p += 1
        for g, hijo in ramas.items():
            rec(hijo, {**cond, var: g})

    rec(sub, {COL_FV: raiz[0], "Sector": raiz[1]})
    return z, h, p


def evaluacion_cruzada(reg, cajas, opts):
    """Matrices (cajas x candidatos) de Z, HHI y P."""
    ids = np.array(reg.filas)  # n_t x 10
    n_c, n_t = len(cajas), len(ids)
    Z = np.zeros((n_c, n_t)); H = np.zeros((n_c, n_t)); P = np.zeros((n_c, n_t), dtype=int)
    for i, c in enumerate(cajas):
        cache = {}
        for r, raiz in enumerate(RAICES):
            sz, sh, sp = np.array([evaluar_subarbol(s_, raiz, opts[c], cache) for s_ in reg.subs[r]]).T
            Z[i] += sz[ids[:, r]]
            H[i] += sh[ids[:, r]]
            P[i] += sp[ids[:, r]].astype(int)
    return Z, H, P


# =============================================================================
# PODA DE DOMINADOS
# =============================================================================
def podar_dominados(perdida, pen):
    """Índices de los candidatos que sobreviven. t sobra si otro s cumple, en TODAS las cajas,
    L(s, c) <= L(t, c) y P(s, c) <= P(t, c) (en las cajas donde t no es admisible, cualquier s vale).
    Cambiar t por s en cualquier solución no empeora ni la peor pérdida ni la suma de P ni la suma de
    pérdidas, así que la poda conserva el óptimo de las tres etapas del p-centro. De los candidatos con
    vectores idénticos se queda uno (son intercambiables en las tres etapas)."""
    adm = np.isfinite(perdida)
    V = np.vstack([perdida, np.where(adm, pen, np.inf)]).T  # n_t x 2·n_c
    vivos = np.flatnonzero(adm.any(axis=0))
    # Duplicados exactos (redondeando para no separar por ruido numérico)
    _, primeros = np.unique(np.round(V[vivos], 9), axis=0, return_index=True)
    vivos = vivos[np.sort(primeros)]
    # Orden: un dominador va siempre antes que su dominado (más cajas admisibles, menos pérdida, menos P)
    suma_l = np.where(adm, perdida, 0).sum(axis=0)
    suma_p = np.where(adm, pen, 0).sum(axis=0)
    orden = vivos[np.lexsort((suma_p[vivos], suma_l[vivos], -adm[:, vivos].sum(axis=0)))]
    K = np.empty((len(orden), V.shape[1]))
    m = 0
    quedan = []
    for t in orden:
        v = V[t]
        if m and np.all(K[:m] <= v + 1e-12, axis=1).any():
            continue
        K[m] = v
        m += 1
        quedan.append(t)
    return np.array(quedan)


# =============================================================================
# p-CENTRO CON PROGRAMACIÓN LINEAL ENTERA
# =============================================================================
def p_centro(perdida, pen, k, limite_s=MILP_LIMITE_S):
    """perdida, pen: arrays (cajas x candidatos); perdida = inf donde no es admisible.
    Devuelve dict con la asignación caja -> candidato, la peor pérdida y el estado de cada etapa,
    o None si alguna caja no tiene ningún candidato admisible."""
    n_c, n_t = perdida.shape
    if not np.isfinite(perdida).any(axis=1).all():
        return None
    c_idx, t_idx = np.nonzero(np.isfinite(perdida))
    n_x = len(c_idx)
    n_var = n_x + n_t + 1          # variables: [x_ct | y_t | L]
    i_L = n_x + n_t
    j = np.arange(n_x)
    filas, cols, vals, lb, ub = [], [], [], [], []
    # cada caja, a un árbol: sum_t x_ct = 1
    filas.append(c_idx); cols.append(j); vals.append(np.ones(n_x)); lb += [1] * n_c; ub += [1] * n_c
    # solo a árboles elegidos: x_ct - y_t <= 0
    r0 = n_c
    filas += [r0 + j, r0 + j]; cols += [j, n_x + t_idx]; vals += [np.ones(n_x), -np.ones(n_x)]
    lb += [-np.inf] * n_x; ub += [0] * n_x
    # como mucho k árboles
    r1 = r0 + n_x
    filas.append(np.full(n_t, r1)); cols.append(n_x + np.arange(n_t)); vals.append(np.ones(n_t)); lb.append(0); ub.append(k)
    # pérdida de cada caja <= L
    r2 = r1 + 1
    filas += [r2 + c_idx, r2 + np.arange(n_c)]; cols += [j, np.full(n_c, i_L)]
    vals += [perdida[c_idx, t_idx], -np.ones(n_c)]; lb += [-np.inf] * n_c; ub += [0] * n_c
    A = coo_matrix((np.concatenate(vals), (np.concatenate(filas), np.concatenate(cols))),
                   shape=(r2 + n_c, n_var)).tocsr()
    integr = np.r_[np.ones(n_x + n_t), 0]
    bounds = Bounds(np.zeros(n_var), np.r_[np.ones(n_x + n_t), np.inf])
    vec_perd = perdida[c_idx, t_idx]
    vec_pen = pen[c_idx, t_idx].astype(float)
    estados = []

    def resolver(obj, extra=()):
        res = milp(obj, constraints=[LinearConstraint(A, lb, ub)] + list(extra), integrality=integr,
                   bounds=bounds, options={"time_limit": limite_s})
        estados.append("óptimo" if res.status == 0 else res.message)
        assert res.x is not None, res.message
        return res

    obj = np.zeros(n_var); obj[i_L] = 1                      # a) peor pérdida
    res = resolver(obj)
    L_opt = res.x[i_L]
    fija_L = LinearConstraint(np.eye(1, n_var, i_L), -np.inf, L_opt + 1e-9 + 1e-7 * abs(L_opt))
    obj = np.zeros(n_var); obj[:n_x] = vec_pen               # b) suma de P
    res = resolver(obj, [fija_L])
    fija_P = LinearConstraint(np.r_[vec_pen, np.zeros(n_t + 1)].reshape(1, -1), -np.inf, res.fun + 1e-6)
    obj = np.zeros(n_var); obj[:n_x] = vec_perd              # c) suma de pérdidas
    res = resolver(obj, [fija_L, fija_P])
    asign = {int(c_idx[q]): int(t_idx[q]) for q in np.flatnonzero(res.x[:n_x] > 0.5)}
    return {"asign": asign, "L": L_opt, "estados": estados, "n_x": n_x}


# =============================================================================
# PRINCIPAL
# =============================================================================
def main():
    tiempos = {}
    if seg_mod.GENERAR_JUGUETE:
        seg_mod.escribir_csv_juguete()
    df_venc, df_viv = leer_datos()
    cajas = sorted(int(c) for c in df_venc["CSB"].unique())

    # 1. DP por caja
    t0 = time.time()
    opts, zmin, base = {}, {}, {}
    reg = Registro()
    n_frentes = 0
    print(f"DP por caja (modo {seg_mod.MODO_TEST}, P_MAX = {P_MAX}, fusiones {seg_mod.FUSIONES}):")
    for c in cajas:
        t1 = time.time()
        venc, viv = df_venc[df_venc["CSB"] == c], df_viv[df_viv["CSB"] == c]
        opt = OptimizadorCaja(*preagregar(venc, viv))
        frente = opt.optimizar()
        assert frente, f"La caja {c} no admite ningún árbol con HHI <= {seg_mod.HHI_MAX} y P <= {P_MAX}"
        opts[c], zmin[c], base[c] = opt, frente[0][0], venc["Saldo_inicio"].sum()
        n_frentes += len(frente)
        for s_ in seleccionar_candidatos(frente):
            reg.anadir(s_)
        print(f"  CSB {c}: frente de {len(frente)}, Z_min = {100 * zmin[c] / base[c]:.2f} %, {time.time() - t1:.1f} s")
    for extra in (arbol_sin_partir(), arbol_actual()):
        reg.anadir(extra)
    tiempos["frentes (DP por caja)"] = time.time() - t0
    n_t = len(reg.filas)
    print(f"Candidatos ({CANDIDATOS}): {n_frentes} puntos de frente en total, {n_t} árboles distintos "
          f"(con el árbol sin partir y el actual); {sum(len(s) for s in reg.subs)} subárboles de raíz distintos")

    # 2-3. Evaluación cruzada
    t0 = time.time()
    Z, H, P = evaluacion_cruzada(reg, cajas, opts)
    admisible = (H <= seg_mod.HHI_MAX + 1e-9) & (P <= P_MAX)
    zmin_v = np.array([zmin[c] for c in cajas])[:, None]
    base_v = np.array([base[c] for c in cajas])[:, None]
    assert np.where(admisible, Z - zmin_v, 0).min() > -1e-6 * base_v.max(), "Pérdida negativa: Z_min mal calculada"
    perdidas = {"porcentaje": np.where(admisible, 100 * (Z - zmin_v) / base_v, np.inf),
                "euros": np.where(admisible, Z - zmin_v, np.inf)}
    tiempos["evaluación cruzada"] = time.time() - t0
    print(f"Evaluación cruzada: {len(cajas)} cajas x {n_t} candidatos; pares admisibles: {admisible.mean():.0%}")

    # 5. Poda y 6. p-centro, para cada K y cada unidad
    resultados = {}
    for unidad, perd in perdidas.items():
        t0 = time.time()
        quedan = podar_dominados(perd, P)
        tiempos[f"poda ({unidad})"] = time.time() - t0
        print(f"Poda de dominados ({unidad}): de {n_t} a {len(quedan)} candidatos")
        for k in K_COMPARAR:
            t0 = time.time()
            sol = p_centro(perd[:, quedan], P[:, quedan], k)
            tiempos[f"MILP ({unidad}, K = {k})"] = time.time() - t0
            if sol is None:
                print(f"  [{unidad}] K = {k}: sin solución")
                continue
            sol["asign"] = {i: int(quedan[t]) for i, t in sol["asign"].items()}
            resultados[(unidad, k)] = sol
            peor_pct = max(perdidas["porcentaje"][i, t] for i, t in sol["asign"].items())
            print(f"  [{unidad}] K = {k}: peor pérdida = "
                  + (f"{sol['L']:.2f} puntos de %" if unidad == "porcentaje"
                     else f"{sol['L'] / 1e6:.2f} M€ ({peor_pct:.2f} puntos de %)")
                  + f"; {sol['n_x']} variables x; estado: {', '.join(sol['estados'])}; "
                  f"{tiempos[f'MILP ({unidad}, K = {k})']:.1f} s")

    # Detalle de la solución principal
    sol = resultados[(PERDIDA_EN, K_GRUPOS)]
    asign = sol["asign"]
    for i, t in asign.items():  # verificación contra el cálculo directo (salida del modelo)
        c = cajas[i]
        venc, viv = df_venc[df_venc["CSB"] == c], df_viv[df_viv["CSB"] == c]
        z2, h2 = calcular_Z(salida_modelo(venc, reg.arbol(t))), calcular_HHI(viv, reg.arbol(t))
        assert np.isclose(Z[i, t], z2, rtol=1e-9, atol=1e-6) and abs(H[i, t] - h2) < 1e-6, (c, Z[i, t], z2, H[i, t], h2)
    print("\nVerificación OK: Z y HHI de la evaluación cruzada coinciden con el cálculo directo en la solución.")

    print("\n" + "=" * 78)
    print(f"Solución con K = {K_GRUPOS} y pérdida en {PERDIDA_EN}")
    arboles = sorted(set(asign.values()), key=lambda t: min(i for i, tt in asign.items() if tt == t))
    for g, t in enumerate(arboles, 1):
        miembros = [i for i, tt in asign.items() if tt == t]
        print(f"\nGrupo {g}: {len(miembros)} cajas, árbol con {len(hojas(reg.arbol(t)))} segmentos")
        filas = [{"CSB": cajas[i], "perfil": seg_mod.CAJAS_JUGUETE.get(cajas[i], (None, None, "?"))[2],
                  "Z_min %": round(100 * zmin[cajas[i]] / base[cajas[i]], 2),
                  "Z %": round(100 * Z[i, t] / base[cajas[i]], 2),
                  "pérdida (pts %)": round(perdidas["porcentaje"][i, t], 2), "HHI": round(H[i, t]), "P": P[i, t]}
                 for i in miembros]
        print("  " + pd.DataFrame(filas).to_string(index=False).replace("\n", "\n  "))
        imprimir_arbol(reg.arbol(t))

    otra = "euros" if PERDIDA_EN == "porcentaje" else "porcentaje"
    if (otra, K_GRUPOS) in resultados:
        a2 = resultados[(otra, K_GRUPOS)]["asign"]
        grupos = lambda a: sorted(sorted(cajas[i] for i, tt in a.items() if tt == t) for t in set(a.values()))
        print(f"\nCon la pérdida en {otra}, los grupos {'son los mismos' if grupos(a2) == grupos(asign) else 'cambian'}: "
              f"{grupos(a2)}")

    print("\nTiempos por fase (s):")
    for fase, s in tiempos.items():
        print(f"  {fase:<28} {s:8.1f}")


if __name__ == "__main__":
    main()
