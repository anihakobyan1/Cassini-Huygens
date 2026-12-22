# compare_ksp.py - сравнение модели с полётом в KSP (Tekto)
# Вход:  data/ksp/theoretical_ksp.csv (ksp_model.py), data/ksp/main_flight/ksp_telemetry.csv
# Выход: data/figures/comparison_ksp.png и числа для п. 3.5 отчёта
#     delta(t) = |V_модель - V_KSP| / |V_KSP| * 100 %     (9)
#     RMSE = sqrt(mean((h_модель - h_KSP)^2))          (10)
import os

import numpy as np
import matplotlib.pyplot as plt

# ---------- Модель и основной полёт KSP ----------
model = np.loadtxt("data/ksp/theoretical_ksp.csv", delimiter=",", skiprows=1)
t_m, h_m, V_m, stage_m = model[:, 0], model[:, 1], model[:, 4], model[:, 5]
raw = np.genfromtxt("data/ksp/main_flight/ksp_telemetry.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
ksp = raw[raw["situation"] == "flying"]            # только пока зонд в воздухе
t_k, h_k, V_k = ksp["t"], ksp["altitude_asl_m"], ksp["speed_ms"]
stage_k = np.zeros(len(ksp))                       # номер этапа: 1 - без купола, 2 - полураскрыт, 3 - раскрыт
stage_k[ksp["chute_state"] == "armed"] = 1
stage_k[ksp["chute_state"] == "semi_deployed"] = 2
stage_k[ksp["chute_state"] == "deployed"] = 3

# ---------- Модель в те же моменты, что запись KSP ----------
common = t_k <= t_m[-1]
t = t_k[common]
h_real, V_real = h_k[common], V_k[common]
h_model = np.interp(t, t_m, h_m)
V_model = np.interp(t, t_m, V_m)

# ---------- Погрешности (9) и (10) ----------
delta = np.abs(V_model - V_real) / np.abs(V_real) * 100
rmse_h = np.sqrt(np.mean((h_model - h_real) ** 2))
rmse_V = np.sqrt(np.mean((V_model - V_real) ** 2))

# моменты полураскрытия и полного раскрытия купола: первая точка этапа 2 и этапа 3
switch_m = [t_m[stage_m == 2][0], t_m[stage_m == 3][0]]
switch_k = [t_k[stage_k == 2][0], t_k[stage_k == 3][0]]
# участок, где полностью раскрыт купол только у одного из двух
# (-1 с: шаг модели перед раскрытием, +30 с: наполнение купола в игре)
gap_from = min(switch_m[1], switch_k[1]) - 1
gap_to = max(switch_m[1], switch_k[1]) + 30
gap = (t >= gap_from) & (t <= gap_to)

print("                                   Модель        KSP")
print(f"Полураскрытие купола, с         {switch_m[0]:8.0f}   {switch_k[0]:8.0f}")
print(f"Полное раскрытие купола, с      {switch_m[1]:8.0f}   {switch_k[1]:8.0f}")
print(f"Время спуска, с                 {t_m[-1]:8.0f}   {t_k[-1]:8.0f}"
      f"   (расхождение {abs(t_m[-1] - t_k[-1]) / t_k[-1] * 100:.1f} %)")
print(f"Скорость посадки, м/с           {V_m[-1]:8.2f}   {V_k[-1]:8.2f}")
print(f"\nRMSE по высоте:   {rmse_h:.0f} м")
print(f"RMSE по скорости: {rmse_V:.2f} м/с")
print(f"Погрешность по скорости: медиана {np.median(delta):.1f} %, 95 % точек - меньше {np.percentile(delta, 95):.1f} %")
print(f"   без участка несовпадения момента раскрытия ({gap_to - gap_from:.0f} с): "
      f"медиана {np.median(delta[~gap]):.1f} %, максимум {delta[~gap].max():.1f} %")

# ---------- Графики ----------
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

ax1.plot(t_k / 60, h_k / 1000, color="tab:orange", linewidth=1.5, label="KSP (Tekto)")
ax1.plot(t_m / 60, h_m / 1000, color="tab:blue", linewidth=1, label="Модель")
ax1.set_ylabel("Высота над уровнем моря, км")
ax1.legend()

ax2.plot(t_k / 60, V_k, color="tab:orange", linewidth=1.5, label="KSP (Tekto)")
ax2.plot(t_m / 60, V_m, color="tab:blue", linewidth=1, label="Модель")
ax2.set_yscale("log")
ax2.set_ylabel("Скорость, м/с")
ax2.legend()

ax3.plot(t / 60, delta, color="tab:blue")
ax3.set_ylim(0, 100)
ax3.set_ylabel("Погрешность по скорости, %")
ax3.set_xlabel("Время от отделения зонда, мин (игровое)")

for ax in (ax1, ax2, ax3):
    for x in switch_k:
        ax.axvline(x / 60, color="gray", linewidth=0.8)
    ax.grid(True)

plt.tight_layout()
os.makedirs("data/figures", exist_ok=True)
plt.savefig("data/figures/comparison_ksp.png", dpi=150)
print("\nГрафик: data/figures/comparison_ksp.png")
