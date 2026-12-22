# accuracy_check.py - проверка точности численного решения (п. 3.4 отчёта)
# Погрешность RK4 пропорциональна шагу в 4-й степени: если при уменьшении шага результат
# почти не меняется, шаг выбран правильно.
#   Титан: шаг 0,5 с (как в модели), 0,25 с и эталон 0,05 с.
#   KSP:   шаг 0,05 с (как в модели) и эталон 0,01 с.
# Запуск из корня проекта: python tests/accuracy_check.py
import os
import sys

import numpy as np

# скрипт лежит в tests/, а данные и ksp_model.py - в корне проекта
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

# ---------- Титан: исходные данные как в descent_model.py ----------
GM = 8.978e12
R = 2_575_000
y0 = 159_000
v0 = -400
#          до времени, с  m, кг    S, м^2   Cd
stages = [(32.5,         287.60,  54.11,  0.55),
          (900.0,        206.91,  54.11,  0.55),
          (None,         201.51,   7.21,  0.70)]   # None - до поверхности

table = np.loadtxt("data/titan_density_profile.csv", delimiter=",", skiprows=1)
table_h = table[:, 0]
table_log_rho = np.log(table[:, 1])


def equations(state, m, S, Cd):
    y, v = state
    rho = np.exp(np.interp(y, table_h, table_log_rho))
    return np.array([v, -GM / (R + y) ** 2 - Cd * rho * S / (2 * m) * v * abs(v)])


def rk4_step(state, dt, m, S, Cd):
    k1 = equations(state, m, S, Cd)
    k2 = equations(state + dt / 2 * k1, m, S, Cd)
    k3 = equations(state + dt / 2 * k2, m, S, Cd)
    k4 = equations(state + dt * k3, m, S, Cd)
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# решение с шагом dt; высоту и скорость запоминаем в целые секунды, чтобы сравнивать
# расчёты с разным шагом в одни и те же моменты
def solve_titan(dt):
    steps_per_second = round(1 / dt)
    heights = [y0]
    speeds = [v0]
    step = 0
    t = 0.0
    state = np.array([y0, v0], dtype=float)
    for t_end, m, S, Cd in stages:
        while t_end is None or t < t_end - 1e-9:
            new_state = rk4_step(state, dt, m, S, Cd)
            if new_state[0] <= 0:                          # поверхность внутри шага
                part = state[0] / (state[0] - new_state[0])
                return np.array(heights), np.array(speeds), t + part * dt
            step = step + 1
            t = step * dt              # так время не накапливает ошибку округления
            state = new_state
            if step % steps_per_second == 0:
                heights.append(state[0])
                speeds.append(state[1])


y1, v1, land1 = solve_titan(0.5)
y2, v2, land2 = solve_titan(0.25)
y3, v3, land3 = solve_titan(0.05)

n = min(len(y1), len(y2), len(y3))
print("Титан")
print(f"  шаг 0,5 с против 0,25 с: разница по высоте до {np.abs(y1[:n] - y2[:n]).max():.1e} м, "
      f"по скорости до {np.abs(v1[:n] - v2[:n]).max():.1e} м/с")
print(f"  шаг 0,5 с против эталона: разница по высоте до {np.abs(y1[:n] - y3[:n]).max():.1e} м, "
      f"по скорости до {np.abs(v1[:n] - v3[:n]).max():.1e} м/с")
print(f"  время посадки: {land1:.2f} с (0,5 с), {land2:.2f} с (0,25 с), {land3:.2f} с (эталон)")

# ---------- KSP: та же модель ksp_model.py с шагом 0,05 с и 0,01 с ----------
print("\nKSP (ksp_model.py запускается при импорте)")
import ksp_model as km

start = [km.R + km.h0, km.vr0, km.vt0]
model = np.array(km.solve(km.equations, start))   # DT = 0,05 с, как в модели
km.DT = 0.01                                        # solve берёт шаг из km.DT
fine = np.array(km.solve(km.equations, start))

t_common = np.arange(0, min(model[-1, 0], fine[-1, 0]), 1.0)
dh = np.abs(np.interp(t_common, model[:, 0], model[:, 1]) - np.interp(t_common, fine[:, 0], fine[:, 1]))
dV = np.abs(np.interp(t_common, model[:, 0], model[:, 4]) - np.interp(t_common, fine[:, 0], fine[:, 4]))
print(f"  шаг 0,05 с против 0,01 с: разница по высоте до {dh.max():.2f} м, по скорости до {dV.max():.3f} м/с")
print(f"  время посадки: {model[-1, 0]:.2f} с (0,05 с), {fine[-1, 0]:.2f} с (0,01 с)")
