# ksp_model.py - математическая модель спуска зонда в KSP (Tekto), система (13)
#     dr/dt   = v_r
#     dv_r/dt = -GM/r^2 + v_t^2/r - k*v_r
#     dv_t/dt = -v_r*v_t/r      - k*v_t
#     k = C_d*S*rho*V / (2m)
# Модель задаётся только константами: планета, парашют, аппарат, начальные условия.
# Подъёмная сила не учитывается.
# Численный метод - Рунге-Кутта 4-го порядка (RK4) с постоянным шагом DT.
# Выход: data/ksp/theoretical_ksp.csv
import numpy as np

# ---------- Планета Tekto (файл мода OPM: data/ksp/Tekto.cfg) ----------
R = 280_000                       # м, радиус (radius)
g0 = 0.2503 * 9.80665             # м/с^2, ускорение у поверхности (geeASL)
GM = g0 * R ** 2                  # м^3/с^2

#                высота, м   давление, кПа        (pressureCurve)
pressure_table = np.array([[0, 124.62975], [1000, 111.096], [3000, 87.6643], [6000, 60.5584],
                           [9000, 41.3176], [12000, 28.0070], [15000, 18.9613], [20000, 9.97089],
                           [25000, 5.32110], [30000, 2.86917], [35000, 1.56612], [40000, 0.872768],
                           [50000, 0.297566], [60000, 0.120956], [70000, 0.0570970],
                           [80000, 0.0290375], [87500, 0.0181146]])
#                   высота, м   температура, К    (temperatureCurve)
temperature_table = np.array([[0, 93.7], [26250, 69], [45750, 69], [67750, 87], [95000, 90]])
M_gas = 0.0289644                 # кг/моль, молярная масса газа (atmosphereMolarMass)
GAMMA = 1.48                      # показатель адиабаты (adiabaticIndex)
R_gas = 8.31446                   # Дж/(моль*К), универсальная газовая постоянная
GROUND = 3992.5                   # м, высота рельефа в месте посадки (основной полёт)


def temperature(y):
    return np.interp(y, temperature_table[:, 0], temperature_table[:, 1])


def pressure(y):
    # давление падает почти по экспоненте, поэтому интерполируем его логарифм; кПа -> Па
    return np.exp(np.interp(y, pressure_table[:, 0], np.log(pressure_table[:, 1]))) * 1000


def density(y):
    return pressure(y) * M_gas / (R_gas * temperature(y))      # rho = p*M / (R*T)


def sound_speed(y):
    return np.sqrt(GAMMA * R_gas * temperature(y) / M_gas)     # a = sqrt(gamma*R*T/M)


# ---------- Парашют Mk16 (настройки детали) ----------
P_OPEN = 0.04 * 101325            # Па, minAirPressureToOpen: ниже купол не раскрывается
DEPLOY_ABOVE_GROUND = 2500        # м, deployAltitude: полное раскрытие над рельефом

# высота, где давление равно 0,04 атм; давление убывает с высотой, а np.interp нужна
# возрастающая ось, поэтому берём -ln p
h_semi = np.interp(-np.log(P_OPEN / 1000), -np.log(pressure_table[:, 1]), pressure_table[:, 0])
h_full = GROUND + DEPLOY_ABOVE_GROUND
end_h = [h_semi, h_full, GROUND]  # высота, где заканчивается каждый из трёх этапов

# ---------- Аппарат (ksp_drag.py, испытательный полёт) ----------
m = 646.5                         # кг
CDS_SUBSONIC = 2.50               # м^2, без купола, M < 1
CDS_SUPERSONIC = 5.44             # м^2, без купола, M >= 1
CDS_SEMI = 3.02                   # м^2, полураскрытый купол
CDS_FULL = 617.1                  # м^2, раскрытый купол


def drag_area(n, V, y):
    # n: 0 - без купола, 1 - полураскрыт, 2 - раскрыт
    if n == 0:
        if V / sound_speed(y) >= 1:
            return CDS_SUPERSONIC
        return CDS_SUBSONIC
    if n == 1:
        return CDS_SEMI
    return CDS_FULL


# ---------- Начальные условия (отделение зонда в основном полёте) ----------
h0 = 91_059.0                     # м
vr0 = -1033.35                    # м/с, вертикальная скорость
vt0 = 2465.24                     # м/с, горизонтальная скорость

# в момент полного раскрытия купола k примерно 23 1/с; сопротивление квадратичное,
# поэтому RK4 устойчив при 2*k*DT < 2,785; DT = 0,05 с даёт 2*k*DT ~ 2,3
DT = 0.05                         # с

print(f"GM = {GM:.4e} м^3/с^2")
print(f"Этапы заканчиваются на высотах: {h_semi / 1000:.2f} км (давление 0,04 атм), "
      f"{h_full / 1000:.2f} км (2500 м над рельефом), {GROUND / 1000:.2f} км (поверхность)")


# ---------- Правая часть уравнений ----------
def equations(state, n):
    r, v_r, v_t = state
    V = np.hypot(v_r, v_t)                         # полная скорость sqrt(v_r^2 + v_t^2)
    k = drag_area(n, V, r - R) * density(r - R) * V / (2 * m)
    dv_r = -GM / r ** 2 + v_t ** 2 / r - k * v_r
    dv_t = -v_r * v_t / r - k * v_t
    return np.array([v_r, dv_r, dv_t])


# ---------- Один шаг метода Рунге-Кутты 4-го порядка ----------
def rk4_step(f, state, dt, n):
    k1 = f(state, n)                       # наклон в начале шага
    k2 = f(state + dt / 2 * k1, n)         # в середине шага, по k1
    k3 = f(state + dt / 2 * k2, n)         # в середине шага, по k2
    k4 = f(state + dt * k3, n)             # в конце шага, по k3
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# ---------- Решение по этапам ----------
# f - функция уравнений (её же с другими уравнениями использует tests/ksp_variants.py)
def solve(f, state):
    t = 0.0
    state = np.array(state, dtype=float)
    rows = [(t, state[0] - R, state[1], state[2], np.hypot(state[1], state[2]), 1)]   # начальная точка
    for n in range(3):
        while state[0] - R > end_h[n]:             # этап n идёт до высоты end_h[n]
            new_state = rk4_step(f, state, DT, n)
            if new_state[0] - R <= end_h[n]:       # граница этапа внутри шага
                part = (state[0] - R - end_h[n]) / (state[0] - new_state[0])   # доля шага до неё
                new_state = rk4_step(f, state, part * DT, n)
                t = t + part * DT
            else:
                t = t + DT
            state = new_state
            rows.append((t, state[0] - R, state[1], state[2], np.hypot(state[1], state[2]), n + 1))
    return rows


rows = solve(equations, [R + h0, vr0, vt0])
for n in range(3):
    t_end = max(row[0] for row in rows if row[5] == n + 1)
    print(f"Этап {n + 1} закончился на {end_h[n] / 1000:.2f} км через {t_end:.0f} с")

# ---------- Сохранение ----------
with open("data/ksp/theoretical_ksp.csv", "w", encoding="utf-8") as f:
    f.write("time,altitude,vertical_speed,horizontal_speed,speed,phase\n")
    for t, h, v_r, v_t, V, phase in rows:
        f.write(f"{t:.3f},{h:.2f},{v_r:.4f},{v_t:.4f},{V:.4f},{phase}\n")

print(f"Посадка модели: {rows[-1][0]:.0f} с")
print("Сохранено: data/ksp/theoretical_ksp.csv")
