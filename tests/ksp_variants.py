# ksp_variants.py - модель KSP без частей физики против записи полёта (что даёт каждая часть)
# Константы, уравнения и RK4 берутся из ksp_model.py (import запускает его заново).
# Запуск из корня проекта: python tests/ksp_variants.py (или кнопкой Run в VS Code)
# Вход:  data/ksp/main_flight/ksp_telemetry.csv
# Выход: data/figures/ksp_variants.png
import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.append(".")                # искать ksp_model.py в текущей папке - корне проекта
import ksp_model as km

raw = np.genfromtxt("data/ksp/main_flight/ksp_telemetry.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
ksp = raw[raw["situation"] == "flying"]            # только пока зонд в воздухе
t_k, h_k, V_k = ksp["t"], ksp["altitude_asl_m"], ksp["speed_ms"]


# уравнения (13) без сопротивления: k = 0
def equations_no_drag(state, n):
    r, v_r, v_t = state
    dv_r = -km.GM / r ** 2 + v_t ** 2 / r
    dv_t = -v_r * v_t / r
    return np.array([v_r, dv_r, dv_t])


#           название                               уравнения          v_t в начале  цвет
variants = [("Модель",                                km.equations,      km.vt0,  "tab:blue"),
            ("Без горизонтальной скорости (1D)",      km.equations,      0.0,     "tab:green"),
            ("Без сопротивления и горизонтальной скорости", equations_no_drag, 0.0, "tab:red")]

fig, ax = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
ax[0].plot(t_k / 60, h_k / 1000, color="tab:orange", linewidth=1.5, label="KSP (Tekto)")
ax[1].plot(t_k / 60, V_k, color="tab:orange", linewidth=1.5, label="KSP (Tekto)")

print("KSP: посадка", round(t_k[-1]), "с")
for name, f, vt0, color in variants:
    rows = np.array(km.solve(f, [km.R + km.h0, km.vr0, vt0]))
    T, H, V = rows[:, 0], rows[:, 1], rows[:, 4]   # время, высота, скорость

    # погрешность по скорости - только пока летит вариант (без сопротивления он садится через 79 с)
    flying = t_k <= T[-1]
    delta = np.abs(np.interp(t_k[flying], T, V) - V_k[flying]) / V_k[flying] * 100
    err = abs(T[-1] - t_k[-1]) / t_k[-1] * 100
    print(f"{name}: посадка {T[-1]:.1f} с, ошибка {err:.1f} %, медиана delta {np.median(delta):.1f} %")

    ax[0].plot(T / 60, H / 1000, color=color, label=name)
    ax[1].plot(T / 60, V, color=color, label=name)

ax[0].set_ylabel("Высота над уровнем моря, км")
ax[1].set_ylabel("Скорость, м/с")
ax[1].set_yscale("log")
ax[1].set_xlabel("Время от отделения зонда, мин (игровое)")
for a in ax:
    a.grid(True)
    a.legend(fontsize=9)
plt.tight_layout()
plt.savefig("data/figures/ksp_variants.png", dpi=110)
print("График: data/figures/ksp_variants.png")
