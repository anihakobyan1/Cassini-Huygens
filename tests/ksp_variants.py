# ksp_variants.py - модель KSP без частей физики против записи полёта (что даёт каждая часть)
# Константы, уравнения и RK4 берутся из ksp_model.py (import запускает его заново).
# Запуск из корня проекта: python tests/ksp_variants.py
# Вход:  data/ksp/main_flight/ksp_telemetry.csv
# Выход: data/figures/ksp_variants.png
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

# скрипт лежит в tests/, а данные и ksp_model.py - в корне проекта
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import ksp_model as km

raw = np.genfromtxt("data/ksp/main_flight/ksp_telemetry.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
ksp = raw[raw["situation"] == "flying"]            # только пока зонд в воздухе
t_k, h_k, V_k = ksp["t"], ksp["altitude_asl_m"], ksp["speed_ms"]


# уравнения (11) без сопротивления: k = 0
def equations_no_drag(state, n):
    r, v_r, v_t = state
    dv_r = -km.GM / r ** 2 + v_t ** 2 / r
    dv_t = -v_r * v_t / r
    return np.array([v_r, dv_r, dv_t])


#           название                                  уравнения             v_t в начале  цвет
variants = [("модель (как в ksp_model.py)",              km.equations,         km.vt0,  "tab:blue"),
            ("без горизонтальной скорости (1D)",         km.equations,         0.0,     "tab:green"),
            ("без сопротивления и без гориз. скорости",  equations_no_drag,    0.0,     "tab:red")]

fig, ax = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
ax[0].plot(t_k / 60, h_k / 1000, color="tab:orange", linewidth=1.5, label="KSP (запись полёта)")
ax[1].plot(t_k / 60, V_k, color="tab:orange", linewidth=1.5, label="KSP (запись полёта)")

print(f"\n{'вариант':42s} {'посадка, с':>10s} {'ошибка':>8s} {'медиана delta':>10s}")
print(f"{'KSP':42s} {t_k[-1]:10.0f}")
for name, f, vt0, color in variants:
    rows = np.array(km.solve(f, [km.R + km.h0, km.vr0, vt0]))
    T, H, V = rows[:, 0], rows[:, 1], rows[:, 4]   # время, высота, скорость

    both = t_k <= T[-1]
    V_model = np.interp(t_k[both], T, V)
    delta = np.abs(V_model - V_k[both]) / V_k[both] * 100
    err = abs(T[-1] - t_k[-1]) / t_k[-1] * 100
    print(f"{name:42s} {T[-1]:10.0f} {err:7.1f}% {np.median(delta):9.1f}%")

    ax[0].plot(T / 60, H / 1000, color=color, label=name)
    ax[1].plot(T / 60, V, color=color, label=name)

ax[0].set_ylabel("высота над уровнем моря, км")
ax[1].set_ylabel("скорость, м/с")
ax[1].set_yscale("log")
ax[1].set_xlabel("время от отделения зонда, мин (игровое)")
for a in ax:
    a.grid(True)
    a.legend(fontsize=9)
ax[0].set_title("Модель KSP: что даёт каждая часть физики")
plt.tight_layout()
os.makedirs("data/figures", exist_ok=True)
plt.savefig("data/figures/ksp_variants.png", dpi=110)
print("\nГрафик: data/figures/ksp_variants.png")
