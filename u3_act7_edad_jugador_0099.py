# =====================================================
# EJEMPLO 2: Predicción de EDAD DEL JUGADOR
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
# anais medina NC 0099

# 2️⃣ CREAR LOS DATOS (30 jugadores)
np.random.seed(7)
Edad_jugador = np.arange(18, 48).reshape(-1, 1)

# Edad base de los jugadores
rendimiento = 100 - 0.8 * Edad_jugador.flatten() + np.random.normal(0, 1.2, 30)

datos = pd.DataFrame({
    'Edad_jugador': Edad_jugador.flatten(),
    'Rendimiento': rendimiento
})

print("📊 Primeros 5 jugadores registrados:")
print(datos.head())

# 3️⃣ SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Edad_jugador']]
y = datos['Rendimiento']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ PREDECIR
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 MSE: {mse:.2f}")
print(f"📈 R²: {r2:.3f}")
print(f"📐 Fórmula: Rendimiento = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * Edad_jugador")

# 7️⃣ PREDECIR EDADES FUTURAS (48 al 57)
edades_futuras = np.arange(48, 58).reshape(-1, 1)
rendimiento_futuro = modelo.predict(edades_futuras)

print("\n🔮 Predicción del rendimiento para los próximos 10 jugadores:")
for edad, r in zip(edades_futuras.flatten(), rendimiento_futuro):
    print(f"   Edad {edad:2d} → Rendimiento: {r:.2f}")

# 8️⃣ VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos históricos
sns.scatterplot(x=X_train['Edad_jugador'], y=y_train,
                color='dodgerblue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Edad_jugador'], y=y_test,
                color='crimson', s=100, marker='X', label='Prueba')

# Línea de tendencia histórica
x_linea = np.arange(18, 48).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Modelo (histórico)')

# Predicción futura
plt.plot(edades_futuras, rendimiento_futuro, color='purple',
         linewidth=2, linestyle='--', marker='o', label='Predicción futura')

plt.title('⚽ Predicción del Rendimiento a partir de la Edad del Jugador',
          fontsize=14, fontweight='bold')
plt.xlabel('Edad del jugador')
plt.ylabel('Rendimiento')
plt.legend()
plt.tight_layout()
plt.show()
print("anais medina NC 0099")