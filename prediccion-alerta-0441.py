import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

## Ramirez Azul NC 0441 NL 47
os.makedirs("datos", exist_ok=True)

# Ejercicio No 47: Predicción de alerta sísmica (Ruido ambiental vs Onda P)
datos_sismos = {
    "Sensor_ID": [f"SIS-{i:03d}" for i in range(1, 13)],
    "Aceleracion_cm_s2": [0.2, 0.3, 18.5, 22.0, 0.25, 0.18, 0.32, 0.22, 20.0, 24.5, 17.0, 21.0],
    "Frecuencia_Dominante": [25, 28, 3.5, 2.8, 26, 24, 29, 27, 3.2, 2.5, 4.0, 3.0],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]  # 0=Tráfico/Ruido, 1=Sismo Real, -1=Sin etiquetar
}

df = pd.DataFrame(datos_sismos)
df.to_csv("datos/sismos.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    0: "Tráfico/Ruido (0)",
    1: "Sismo Real (1)"
}))

X = df[["Aceleracion_cm_s2", "Frecuencia_Dominante"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad para auto-etiquetar)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando los 4 datos etiquetados y los 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Tráfico/Ruido", 1: "SISMO REAL DETECTADO"})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())

print("\nEjemplos de sismos reales descubiertos automáticamente:")
print(df[(df["Etiqueta"] == -1) & (df["Prediccion_Final"] == 1)])

# ==========================================
# GRÁFICAS COMPARATIVAS
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Lo que sabía el sistema al principio
sns.scatterplot(
    data=df, x="Frecuencia_Dominante", y="Aceleracion_cm_s2",
    hue="Etiqueta", palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=120, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (Sin Etiquetar en Gris)")
axes[0].set_xlabel("Frecuencia Dominante (Hz)")
axes[0].set_ylabel("Aceleración (cm/s²)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df, x="Frecuencia_Dominante", y="Aceleracion_cm_s2",
    hue="Estado_Final", palette={"Tráfico/Ruido": "dodgerblue", "SISMO REAL DETECTADO": "crimson"},
    s=120, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Alertas Propagadas)")
axes[1].set_xlabel("Frecuencia Dominante (Hz)")
axes[1].set_ylabel("Aceleración (cm/s²)")

plt.tight_layout()
plt.show()

print("\nRamirez Azul NC 0441 NL 47")