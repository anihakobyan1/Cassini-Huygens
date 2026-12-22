# prepare_titan_density.py - таблица плотности атмосферы Титана по измерениям прибора HASI
# Вход:  data/HASI_L4_ATMO_PROFILE_DESCEN.TAB
# Выход: data/titan_density_profile.csv
import numpy as np

# ---------- Чтение измерений и сортировка по высоте ----------
data = np.loadtxt("data/HASI_L4_ATMO_PROFILE_DESCEN.TAB", delimiter=";")
height = data[:, 1]        # м
density = data[:, 4]       # кг/м^3

order = np.argsort(height)  # номера строк в порядке возрастания высоты
height = height[order]
density = density[order]
print("Измерений в файле:", len(height))

# ---------- Продолжение до 160 км: rho = rho0*exp(-h/H) по точкам выше 120 км ----------
# логарифм плотности линейно зависит от высоты: ln rho = c + k*h, прямую подбирает polyfit
top = height > 120_000
k, c = np.polyfit(height[top], np.log(density[top]), 1)
h_160 = 160_000.0
rho_160 = np.exp(c + k * h_160)
print(f"Шкала высот над 120 км: H = {-1 / k / 1000:.1f} км")

height = np.append(height, h_160)
density = np.append(density, rho_160)

# ---------- Сохранение ----------
with open("data/titan_density_profile.csv", "w", encoding="utf-8") as f:
    f.write("altitude_m,density_kg_m3\n")
    for h, rho in zip(height, density):
        f.write(f"{h:.1f},{rho:.6g}\n")

print("Сохранено строк:", len(height), "-> data/titan_density_profile.csv")
