BSD Engine v4.1 — Motor Numérico para el Problema Birch–Swinnerton–Dyer

Autor: José Zamora (Hanzzel Corp ∑Δ9)

📌 Descripción General

Este proyecto nació con un objetivo simple:
entender y reconstruir desde cero el análisis numérico del problema de Birch–Swinnerton–Dyer (BSD) sin depender de software especializado como Sage, PARI/GP o Magma.

Durante el proceso desarrollé varias versiones experimentales hasta llegar a una versión experimental: BSD Engine v4.1. El motor implementa cálculos y estimaciones numéricas para curvas elípticas; la cobertura, precisión y validez de cada componente deben evaluarse por separado.

Todo el código es abierto, transparente y reproducible.

📌 Qué hace este motor
1. Interpreta curvas elípticas en forma general

El motor acepta coeficientes generales (a1, a2, a3, a4, a6) y determina automáticamente si puede reducirse a un modelo más simple.
Cuando esto es posible, usa el modelo reducido para mejorar precisión y velocidad.

2. Calcula invariantes fundamentales

Automáticamente obtiene:

b₂, b₄, b₆, b₈

discriminante Δ

invariante j
Estos valores permiten entender la estructura algebraica de la curva.

3. Construye los coeficientes de la función L

Analiza primos relevantes y genera los coeficientes necesarios para la expansión numérica de la función L asociada a la curva.

4. Evalúa la función L en el punto crítico

Este es un componente central del análisis numérico BSD. El motor implementa integraciones y aproximaciones cuya precisión debe contrastarse con casos de referencia y software especializado.

5. Detecta el rango

Compara las derivadas de la función L en s = 1 y estima el rango de la curva según el orden de anulación.

6. Calcula el período real

Incluye integración real para curvas en modelo corto y aproximación extendida para curvas generales.

7. Estima torsión, regulador y Tamagawa

Si no detecta torsión explícita, puede aplicar valores de respaldo para continuar la exploración. Esos valores no deben interpretarse como invariantes demostrados.

8. Estima el valor de Sha

Usa la fórmula BSD con los valores disponibles para producir una estimación exploratoria de Sha. No calcula ni determina el grupo Sha de forma rigurosa.

📌 Pruebas Incluidas

El motor incluye dos tests automáticos:

✔ Curva de rango 2

Permite verificar sensibilidad en la detección de derivadas nulas.

✔ Curva clásica 5077a1 (rango 3)

Una curva difícil que obliga al motor a trabajar en forma general.
Es un benchmark utilizado frecuentemente en bibliografía especializada.

📌 Estructura del Proyecto
PROBLEMAS_MATEMATICO_4/
│
├── BSD_Engine_v3.2.py
├── BSD_Engine_v3.py
├── BSD_Engine_v4.0.py
├── BSD_Engine_v4.0-FULL.py      ← versión base del motor
├── BSD_Experimental_Engine_v2.py
├── BSD_Experimental_Engine.py
└── README.md


La versión completa disponible en la raíz es `BSD_Engine_v4.0-FULL.py`. El archivo conserva internamente la identificación **BSD Engine v4.1** en sus encabezados; se mantiene el nombre de archivo histórico para que el comando coincida con la ruta real del repositorio.

Incluye:

modelo general

modelo corto

análisis completo BSD

módulos internos organizados

impresión clara de resultados

📌 Cómo ejecutarlo
1. Requisitos

Python 3.10 o superior

mpmath

sympy

Instalar dependencias:

pip install mpmath sympy

2. Ejecutar el motor
python BSD_Engine_v4.1-FULL.py


El programa ejecutará automáticamente:

prueba de rango 2

prueba de curva 5077a1

cálculo BSD completo

📌 Qué aporta este trabajo

Este motor es el resultado de varias iteraciones:

Primero escribí prototipos simples para entender cómo se comportaban las curvas paso a paso.
Luego incorporé integración numérica, expansión analítica y herramientas más precisas.
Finalmente repliqué técnicas que normalmente solo existen en software matemático avanzado.

Lo que se obtuvo es:

✔ una herramienta numérica experimental, con componentes cuya precisión requiere validación

✔ escrita desde cero

✔ totalmente transparente

✔ extensible a futuros trabajos

✔ disponible para inspección y experimentación

Este motor es también la base para avanzar hacia un análisis más profundo, incluido el estudio del problema BSD desde mi propio marco matemático NCT.

📌 Licencia y Uso

Código abierto.
Libre para investigación, docencia y experimentación.

📌 Contacto

José Zamora — Hanzzel Corp ∑Δ9

---

## Dirección de investigación y autoría

**José Zamora — Investigador principal independiente (Independent Principal Investigator), Hanzzel Corp.**

Este repositorio es un proyecto individual del ecosistema Hanzzel Corp. La relación técnica de este proyecto con NCT, cuando existe, se limita al alcance descrito en esta documentación; la pertenencia institucional no implica integración adicional ni valida resultados más allá de la evidencia documentada aquí.
