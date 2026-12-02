
# =====================================================
# EJEMPLO 1: PREDICCIÓN DE VELOCIDAD DE SAQUE
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
#Anais Medina NC 0099
# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 saques)
# Altura del lanzamiento de la pelota en metros
np.random.seed(42)
altura_lanzamiento = np.random.uniform(1.50, 2.50, 20)

# Velocidad de saque en km/h generada con una fórmula + ruido
velocidad_saque = 100 + 40 * (altura_lanzamiento - 1.5) + np.random.normal(0, 5, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Altura_Lanzamiento_m': altura_lanzamiento,
    'Velocidad_Saque_kmh': velocidad_saque
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (altura del lanzamiento)
# y = salida (velocidad del saque)
X = datos[['Altura_Lanzamiento_m']]
y = datos['Velocidad_Saque_kmh']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Velocidad = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Altura")

# 7️⃣ PREDECIR UN CASO NUEVO
nueva_altura = np.array([[2.00]])  # lanzamiento de 2 metros
velocidad_predicha = modelo.predict(nueva_altura)

print(f"\n🎾 Para un lanzamiento de 2.00 m, la velocidad de saque predicha es: {velocidad_predicha[0]:.2f} km/h")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Altura_Lanzamiento_m'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Altura_Lanzamiento_m'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(1.5, 2.5, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(2.00, velocidad_predicha, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title('🎾 Predicción de Velocidad de Saque', fontsize=14, fontweight='bold')
plt.xlabel('Altura del lanzamiento (m)')
plt.ylabel('Velocidad del saque (km/h)')
plt.legend()
plt.tight_layout()
plt.show()
print("Anais Medina NC 0099") 