# ksp_drag.py - константы зонда по испытательному полёту в KSP ("продувка"): масса и C_d*S
#     C_d*S = F_сопр / q          (q - скоростной напор rhoV^2/2)
#     M = V / a,  a = sqrt(gamma*R*T/M)   (число Маха; a - скорость звука по температуре Tekto.cfg)
# До раскрытия купола C_d*S разное на дозвуке и на сверхзвуке, поэтому для этого этапа
# две константы: M < 1 и M >= 1. Для полураскрытого и раскрытого купола - по одной.
# Константы берутся из ИСПЫТАТЕЛЬНОГО полёта, а модель проверяется на ОСНОВНОМ,
# поэтому основной полёт в построение модели не попадает.
# Вход:  data/ksp/test_flight/ksp_telemetry.csv
# Выход: числа для ksp_model.py (печатаются)
import numpy as np

TEST_FLIGHT = "data/ksp/test_flight/ksp_telemetry.csv"
GAMMA = 1.48                      # показатель адиабаты (adiabaticIndex)
M_gas = 0.0289644                 # кг/моль, молярная масса (atmosphereMolarMass)
R_gas = 8.31446                   # Дж/(моль*К), универсальная газовая постоянная
#                   высота, м   температура, К    (temperatureCurve)
temperature_table = np.array([[0, 93.7], [26250, 69], [45750, 69], [67750, 87], [95000, 90]])

# ---------- Испытательный полёт (только пока зонд в воздухе) ----------
raw = np.genfromtxt(TEST_FLIGHT, delimiter=",", names=True, dtype=None, encoding="utf-8")
test = raw[raw["situation"] == "flying"]
chute = test["chute_state"]
cds = test["drag_n"] / test["dyn_pressure_pa"]     # C_d*S в каждый момент записи, м^2

T = np.interp(test["altitude_asl_m"], temperature_table[:, 0], temperature_table[:, 1])
sound = np.sqrt(GAMMA * R_gas * T / M_gas)         # скорость звука на высоте зонда
mach = test["speed_ms"] / sound

# ---------- Константы: медиана по каждому этапу ----------
armed = chute == "armed"                           # этап без купола
subsonic = armed & (mach < 1)
supersonic = armed & (mach >= 1)
semi = chute == "semi_deployed"
full = chute == "deployed"

print("Константы аппарата для ksp_model.py (по испытательному полёту):")
print(f"m = {np.median(test['mass_kg']):.1f}")
print(f"CDS_SUBSONIC = {np.median(cds[subsonic]):.2f}      # без купола, M < 1")
print(f"CDS_SUPERSONIC = {np.median(cds[supersonic]):.2f}    # без купола, M >= 1")
print(f"CDS_SEMI = {np.median(cds[semi]):.2f}          # полураскрытый купол")
print(f"CDS_FULL = {np.median(cds[full]):.1f}          # раскрытый купол")

print("\nРазброс (90 % значений между low и high):")
for name, part in [("без купола, M < 1", subsonic), ("без купола, M >= 1", supersonic),
                   ("полураскрыт", semi), ("раскрыт", full)]:
    low = np.percentile(cds[part], 5)
    high = np.percentile(cds[part], 95)
    print(f"   {name}: медиана {np.median(cds[part]):.2f} м^2, low {low:.2f}, high {high:.2f}")
