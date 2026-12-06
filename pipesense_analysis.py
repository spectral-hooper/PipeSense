# -*- coding: utf-8 -*-
"""
PipeSense: обработка замеров MFL-сканирования (датчик Холла) при зазорах 1, 2 и 3 мм.

Что делает скрипт:
  1. Очищает сырые замеры (сбои контакта, зависшие отсчёты, наладочные прогоны rep = 0).
  2. Разбивает замеры на сканы и подгоняет к каждому S-кривую
        U(x) = a + b(x - x0) + C (x - xc) exp(-(x - xc)^2 / (2 w^2)),
     амплитуда A = 2|C| w e^(-1/2).
  3. Считает амплитуды дефектов, отношения амплитуд при разных зазорах и рост Δd_min.
  4. Машинное обучение (scikit-learn): оценка глубины дефекта по амплитуде и по амплитуде вместе с шириной
     сигнала, проверка «без одного дефекта» (обучение на пяти дефектах, проверка на шестом).

Запуск:  python pipesense_analysis.py
Нужно:   Python 3.9+, numpy, pandas, scipy, scikit-learn  (pip install numpy pandas scipy scikit-learn)
Результаты печатаются на экран и сохраняются в папку results/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import least_squares
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE                      # файлы замеров лежат рядом со скриптом
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

FILES = {1: "zamery_1mm_vse.csv", 2: "zamery_2mm.csv", 3: "zamery_3mm.csv"}
X0 = {"А1": 51.0, "А2": 96.0, "А3": 138.0, "А4": 176.0, "А5": 218.0, "А6": 265.0}   # центры дефектов по разметке, мм
DEPTH = {"А1": 2.71, "А2": 1.64, "А3": 2.46, "А4": 2.38, "А5": 1.12, "А6": 1.56}     # глубины (таблица 2), мм
CENTRAL = ["А2", "А3", "А4", "А5"]                    # дефекты из середины трубы (А1 и А6 - у торцов)
WORK_START = pd.Timestamp("2026-11-22 16:00")         # рабочая серия при 1 мм (раньше - отладка)
DX_BOUND, W_LO, W_HI = 2.0, 0.5, 15.0
E12 = np.exp(-0.5)

# ---------------------------------------------------------------- 1. очистка и разбиение на сканы
raw = pd.concat([pd.read_csv(DATA / f).assign(gap=g) for g, f in FILES.items()], ignore_index=True)
raw["time"] = pd.to_datetime(raw["time"])
bad_contact = (raw.mean_mV < 2000) | (raw.sd_mV > 15)
stuck = raw.sd_mV == 0
debug = raw.rep == 0
print(f"Замеров всего: {len(raw)}; сбой контакта: {bad_contact.sum()}; зависший отсчёт: {stuck.sum()}; "
      f"наладочные прогоны: {(debug & ~bad_contact & ~stuck).sum()}")
clean = raw[~(bad_contact | stuck | debug)].sort_values(["gap", "time"]).reset_index(drop=True)

scan_id, sid, prev = [], 0, None
for _, r in clean.iterrows():
    new = (prev is None or r.gap != prev.gap or r.defect != prev.defect or r.rep != prev.rep
           or (r.time - prev.time) > pd.Timedelta(minutes=10) or r.x_mm < prev.x_mm - 2.0)
    sid += new
    scan_id.append(sid); prev = r
clean["scan_id"] = scan_id
# если точку перемеряли - берём последнее показание
pts = clean.sort_values("time").groupby(["scan_id", "x_mm"], as_index=False).last().sort_values(["scan_id", "x_mm"])
scans = pts.groupby("scan_id").agg(gap=("gap", "first"), defect=("defect", "first"), rep=("rep", "first"),
                                   t0=("time", "min"), n_pts=("x_mm", "size"), x_min=("x_mm", "min"),
                                   x_max=("x_mm", "max"))
scans = scans[scans.n_pts >= 9]                                        # обрывки короче 9 точек не берём
scans = scans[(scans.gap > 1) | (scans.t0 >= WORK_START)].copy()       # для 1 мм - только рабочая серия
scans["step"] = [np.median(np.diff(pts.loc[pts.scan_id == s, "x_mm"])) for s in scans.index]


# ---------------------------------------------------------------- 2. подгонка S-кривой
def model(p, x, x0):
    a, b, C, xc, w = p
    u = x - xc
    return a + b * (x - x0) + C * u * np.exp(-u ** 2 / (2 * w ** 2))


def fit_scan(x, y, x0, fix_w=None):
    """Перебор центра xc (и ширины w): a, b, C находятся методом наименьших квадратов при каждом варианте,
    затем лучший вариант каждого знака C уточняется. Возвращает параметры лучшей подгонки."""
    xcs = np.arange(x0 - DX_BOUND, x0 + DX_BOUND + 1e-9, 0.05)
    ws = [fix_w] if fix_w else np.round(np.arange(W_LO, W_HI + 1e-9, 0.05), 3)
    best = {}
    for xc in xcs:
        u = x - xc
        for w in ws:
            M = np.column_stack([np.ones_like(x), x - x0, u * np.exp(-u ** 2 / (2 * w ** 2))])
            coef = np.linalg.lstsq(M, y, rcond=None)[0]
            sse = np.sum((y - M @ coef) ** 2)
            s = int(np.sign(coef[2]))
            if s and (s not in best or sse < best[s][0]):
                best[s] = (sse, [*coef, xc, w])
    results = []
    for s, (_, p0) in best.items():
        lo = [-np.inf, -np.inf, 0 if s > 0 else -np.inf, x0 - DX_BOUND, W_LO]
        hi = [np.inf, np.inf, np.inf if s > 0 else 0, x0 + DX_BOUND, W_HI]
        if fix_w:
            f = lambda q: model([*q, fix_w], x, x0) - y
            p0c = np.clip(p0[:4], np.array(lo[:4]) + 1e-9, np.array(hi[:4]) - 1e-9)
            r = least_squares(f, p0c, bounds=(lo[:4], hi[:4]), x_scale="jac"); p = [*r.x, fix_w]
            J = r.jac
        else:
            f = lambda q: model(q, x, x0) - y
            p0c = np.clip(p0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
            r = least_squares(f, p0c, bounds=(lo, hi), x_scale="jac"); p = list(r.x)
            J = r.jac
        sse = np.sum(f(r.x) ** 2)
        cov = np.linalg.pinv(J.T @ J) * sse / max(len(y) - J.shape[1], 1)
        results.append((sse, p, np.sqrt(np.abs(np.diag(cov)))))
    return min(results, key=lambda t: t[0])


rows = []
for s, sc in scans.iterrows():
    d = pts[pts.scan_id == s]; x, y = d.x_mm.values, d.mean_mV.values; x0 = X0[sc.defect]
    sse, p, se = fit_scan(x, y, x0)
    rows.append(dict(scan_id=s, free_C=p[2], free_xc=p[3], free_w=p[4], free_A=2 * abs(p[2]) * p[4] * E12))
scans = scans.join(pd.DataFrame(rows).set_index("scan_id"))
# свободная подгонка считается неудачной, если центр или ширина упёрлись в границы, пики S-кривой вне скана
# или ширина меньше шага между точками
scans["free_bad"] = (((scans.free_xc - scans.defect.map(X0)).abs() >= DX_BOUND - 0.01)
                     | (scans.free_w <= W_LO + 0.01) | (scans.free_w >= W_HI - 0.01)
                     | (scans.free_xc - scans.free_w < scans.x_min) | (scans.free_xc + scans.free_w > scans.x_max)
                     | (scans.free_w < scans.step))
W = scans[~scans.free_bad].groupby("gap").free_w.mean().to_dict()
print("Общая ширина S-кривой w, мм:", {g: round(v, 2) for g, v in W.items()})

rows = []
for s, sc in scans.iterrows():
    d = pts[pts.scan_id == s]; x, y = d.x_mm.values, d.mean_mV.values; x0 = X0[sc.defect]
    sse, p, se = fit_scan(x, y, x0, fix_w=W[sc.gap])
    rows.append(dict(scan_id=s, C=p[2], xc=p[3], A=2 * abs(p[2]) * W[sc.gap] * E12,
                     se_A=2 * se[2] * W[sc.gap] * E12, rmse=np.sqrt(sse / len(y))))
scans = scans.join(pd.DataFrame(rows).set_index("scan_id"))
scans["shift"] = scans.xc - scans.defect.map(X0)
scans["included"] = scans["shift"].abs() < DX_BOUND - 0.01     # центр не упёрся в границу ±2 мм
scans.to_csv(OUT / "skany.csv", encoding="utf-8-sig")
inc = scans[scans.included]
print("Сканов в анализе:", inc.groupby("gap").size().to_dict(), "; исключено по границе центра:",
      int((~scans.included).sum()))

# ---------------------------------------------------------------- 3. амплитуды, отношения, рост Δd_min
amp = inc.groupby(["gap", "defect"]).A.agg(["mean", "std", "size"]).rename(columns={"size": "n"})
amp.to_csv(OUT / "amplitudy.csv", encoding="utf-8-sig")
print("\nАмплитуда A, мВ (среднее ± разброс, n):")
print(amp.round(2).unstack(0).to_string())

A = amp["mean"]
ratio = lambda g2, g1, ds: [A[(g2, d)] / A[(g1, d)] for d in ds if (g2, d) in A and (g1, d) in A]
r21, r31 = ratio(2, 1, CENTRAL), ratio(3, 1, CENTRAL)
r32 = ratio(3, 2, ["А1", "А2", "А3", "А4", "А6"])
k32 = np.exp(np.mean(np.log(r32)))
print(f"\nA(2 мм)/A(1 мм), среднее по А2-А5: {np.mean(r21):.2f} ± {np.std(r21, ddof=1):.2f}  (модель 0,40)")
print(f"A(3 мм)/A(1 мм), среднее по А2-А5: {np.mean(r31):.2f} ± {np.std(r31, ddof=1):.2f}  (модель 0,18)")
print(f"A(3 мм)/A(2 мм), пять дефектов: {k32:.2f}  (модель 0,45)")

noise = inc.groupby("gap").se_A.median()
print("Погрешность амплитуды одного скана (шум), мВ:", noise.round(2).to_dict())
pooled = {}
for g in (1, 2, 3):
    gr = [inc[(inc.gap == g) & (inc.defect == d)].A for d in X0]
    gr = [v for v in gr if len(v) > 1]
    pooled[g] = np.sqrt(sum(((v - v.mean()) ** 2).sum() for v in gr) / sum(len(v) - 1 for v in gr))
reg1 = stats.linregress([DEPTH[d] for d in CENTRAL], [A[(1, d)] for d in CENTRAL])
dd1 = 2 * pooled[1] / abs(reg1.slope)
print(f"\nΔd_min при 1 мм ≈ 2·{pooled[1]:.2f}/{reg1.slope:.2f} ≈ {dd1:.2f} мм")
print(f"Рост Δd_min (при одинаковом шуме): 2 мм - в {1 / np.mean(r21):.2f} раза (модель 2,1-2,2), "
      f"3 мм - в {1 / np.mean(r31):.2f} раза (модель 3,7-4,8)")
D5 = ["А1", "А2", "А3", "А4", "А6"]


def pooled_sd(g, ds):
    """Объединённый разброс повторов (SD) по дефектам ds при зазоре g."""
    gr = [inc[(inc.gap == g) & (inc.defect == d)].A for d in ds]
    gr = [v for v in gr if len(v) > 1]
    return np.sqrt(sum(((v - v.mean()) ** 2).sum() for v in gr) / sum(len(v) - 1 for v in gr))


print(f"От 2 к 3 мм: при одинаковом шуме - в {1 / k32:.2f} раза; с измеренным разбросом повторов - в "
      f"{pooled_sd(3, D5) / pooled_sd(2, D5) / k32:.2f} раза (модель 1,7-2,3)")

# ---------------------------------------------------------------- 4. машинное обучение
ml = inc[~inc.free_bad].copy()
ml["depth"] = ml.defect.map(DEPTH)
lin = lambda: make_pipeline(StandardScaler(), LinearRegression())


def leave_one_defect_out(df, feats, make_model):
    """Модель обучается на всех дефектах, кроме одного, и предсказывает глубину этого дефекта."""
    pred = pd.Series(index=df.index, dtype=float)
    for d in df.defect.unique():
        train, test = df[df.defect != d], df[df.defect == d]
        m = make_model().fit(train[feats].values, train.depth.values)
        pred[test.index] = m.predict(test[feats].values)
    return pred


variants = {"без сигнала (средняя глубина)": (["gap"], DummyRegressor),
            "по амплитуде A": (["A", "gap"], lin),
            "по амплитуде A и ширине w": (["A", "free_w", "gap"], lin)}
res = {}
for name, (feats, mk) in variants.items():
    ml[name] = leave_one_defect_out(ml, feats, mk)
    err = (ml[name] - ml.depth).abs()
    res[name] = {"все зазоры": err.mean(), **{f"{g} мм": err[ml.gap == g].mean() for g in (1, 2, 3)}}
res = pd.DataFrame(res).T
res.to_csv(OUT / "ml_oshibki.csv", encoding="utf-8-sig")
print(f"\nМашинное обучение: {len(ml)} сканов. Средняя ошибка глубины, мм (дефект, которого модель не видела):")
print(res.round(2).to_string())
pred = ml.groupby("defect")[["depth", *variants]].mean().round(2)
pred.to_csv(OUT / "ml_prognozy_po_defektam.csv", encoding="utf-8-sig")
print("\nСредний прогноз глубины по дефектам, мм:")
print(pred.to_string())
