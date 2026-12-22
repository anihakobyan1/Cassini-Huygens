# descent_model.py - модель спуска зонда "Гюйгенс" на Титан, система (6)
#     dy/dt = v
#     dv/dt = -GM/(R+y)^2 - Cd*rho(y)*S/(2m) * v*|v|
# Этапы сменяются по бортовому таймеру, как у "Гюйгенса": щит - через 32,5 с, смена купола -
# через 900 с после раскрытия основного купола; последний этап - до касания поверхности.
# Численный метод - Рунге-Кутта 4-го порядка (RK4) с постоянным шагом DT.
# Вход:  data/titan_density_profile.csv
# Выход: data/theoretical_trajectory.csv - time, altitude, velocity, acceleration, phase
import numpy as np

# ---------- Исходные данные ----------
GM = 8.978e12          # м^3/с^2
R = 2_575_000          # м
y0 = 159_000           # м
v0 = -400              # м/с
DT = 0.5               # с, шаг метода

#        название                        до времени, с  m, кг    S, м^2   Cd
stages = [("Основной купол + щит",        32.5,          287.60,  54.11,  0.55),
          ("Основной купол без щита",     900.0,         206.91,  54.11,  0.55),
          ("Стабилизирующий купол",       None,          201.51,   7.21,  0.70)]   # None - до поверхности

# ---------- Плотность атмосферы ----------
table = np.loadtxt("data/titan_density_profile.csv", delimiter=",", skiprows=1)
table_h = table[:, 0]
table_log_rho = np.log(table[:, 1])


def density(y):
    # интерполируем логарифм: плотность убывает почти по экспоненте
    return np.exp(np.interp(y, table_h, table_log_rho))


# ---------- Правая часть уравнений ----------
def equations(state, m, S, Cd):
    y, v = state
    g = GM / (R + y) ** 2
    a = -g - Cd * density(y) * S / (2 * m) * v * abs(v)
    return np.array([v, a])


# ---------- Один шаг метода Рунге-Кутты 4-го порядка ----------
def rk4_step(state, dt, m, S, Cd):
    k1 = equations(state, m, S, Cd)                    # наклон в начале шага
    k2 = equations(state + dt / 2 * k1, m, S, Cd)      # в середине шага, по k1
    k3 = equations(state + dt / 2 * k2, m, S, Cd)      # в середине шага, по k2
    k4 = equations(state + dt * k3, m, S, Cd)          # в конце шага, по k3
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# ---------- Решение по этапам ----------
t = 0.0
state = np.array([y0, v0], dtype=float)
m, S, Cd = stages[0][2], stages[0][3], stages[0][4]
rows = [(t, y0, v0, equations(state, m, S, Cd)[1], 1)]
landed = False

for number, (name, t_end, m, S, Cd) in enumerate(stages, start=1):
    t_begin = t
    while t_end is None or t < t_end - 1e-9:        # этап идёт до своего времени (последний - до земли)
        new_state = rk4_step(state, DT, m, S, Cd)
        if new_state[0] <= 0:                       # поверхность внутри шага
            part = state[0] / (state[0] - new_state[0])   # доля шага до поверхности
            state = rk4_step(state, part * DT, m, S, Cd)
            t = t + part * DT
            landed = True
        else:
            state = new_state
            t = t + DT
        rows.append((t, state[0], state[1], equations(state, m, S, Cd)[1], number))
        if landed:
            break

    print(f"Этап {number}. {name:25s} {t_begin / 60:6.2f} -> {t / 60:6.2f} мин   "
          f"высота {abs(state[0]) / 1000:6.1f} км   скорость {state[1]:7.2f} м/с")

# ---------- Сохранение ----------
with open("data/theoretical_trajectory.csv", "w", encoding="utf-8") as f:
    f.write("time,altitude,velocity,acceleration,phase\n")
    for t, y, v, a, number in rows:
        f.write(f"{t:.3f},{y:.3f},{v:.4f},{a:.5f},{number}\n")

print(f"\nВремя спуска: {rows[-1][0] / 60:.1f} мин,  скорость посадки: {abs(rows[-1][2]):.2f} м/с")
print("Сохранено строк:", len(rows), "-> data/theoretical_trajectory.csv")
