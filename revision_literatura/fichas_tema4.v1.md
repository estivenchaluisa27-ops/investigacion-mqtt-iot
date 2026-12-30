# Tema 4 — Surrogates neuronales (FNO/GNN) de intercambiadores de calor con datos CFD

25 fichas. Todos los DOIs fueron resueltos en OpenAlex el 2026-12-10. Los campos Objetivo/Metodología/Datos/Conclusión son paráfrasis fieles del resumen (abstract) de cada artículo; cuando el resumen no informa un dato, se indica explícitamente.

## 1. Fourier Neural Operator for Parametric Partial Differential Equations
- **Autores:** Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew M. Stuart, Animashree Anandkumar
- **Fecha:** 2021
- **Objetivo:** Formular un operador neuronal que aprenda directamente el mapeo desde cualquier dependencia paramétrica funcional hasta la solución de una EDP, es decir, una familia completa de ecuaciones en lugar de una sola instancia.
- **Metodología:** Operador neuronal de Fourier (FNO) que parametriza el kernel integral directamente en el espacio de Fourier, lo que da una arquitectura expresiva y eficiente. Se experimenta con las ecuaciones de Burgers, Darcy y Navier–Stokes; el resumen no reporta métricas numéricas de error.
- **Datos:** No especificado en el resumen (los experimentos cubren las ecuaciones de Burgers, Darcy y Navier–Stokes; no se informan número de muestras, malla ni rangos de Re/Ra).
- **Conclusión:** Es el primer método basado en aprendizaje automático que modela flujos turbulentos con superresolución zero-shot; resulta hasta tres órdenes de magnitud más rápido que los solvers de EDP tradicionales y supera en precisión a los solvers aprendidos previos a resolución fija.
- **Revista/Fuente:** International Conference on Learning Representations
- **DOI:** https://doi.org/10.48550/arxiv.2010.08895
- **APA:** Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A. M., & Anandkumar, A. (2021). Fourier Neural Operator for Parametric Partial Differential Equations. *International Conference on Learning Representations*. https://doi.org/10.48550/arxiv.2010.08895
- **IEEE:** Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. M. Stuart, and A. Anandkumar, "Fourier Neural Operator for Parametric Partial Differential Equations," *International Conference on Learning Representations*, 2021, doi: 10.48550/arxiv.2010.08895.

## 2. Fourier Neural Operator with Learned Deformations for PDEs on General Geometries
- **Autores:** Zongyi Li, Daniel Zhengyu Huang, Burigede Liu, Animashree Anandkumar
- **Fecha:** 2022
- **Objetivo:** Superar la restricción de la FNO a dominios rectangulares con malla uniforme, extendiéndola a EDPs sobre geometrías arbitrarias.
- **Metodología:** geo-FNO aprende a deformar el dominio físico de entrada, que puede ser irregular, hacia un espacio latente con malla uniforme donde se aplica la FNO con FFT. Admite como entrada nubes de puntos, mallas y parámetros de diseño, y se evalúa en elasticidad, plasticidad, ecuaciones de Euler y de Navier–Stokes, tanto en modelado directo como en diseño inverso.
- **Datos:** No especificado en el resumen (no se reportan geometrías concretas, número de muestras, malla ni rangos de Re).
- **Conclusión:** geo-FNO es 10^5 veces más rápido que los solvers numéricos estándar y el doble de preciso que la interpolación directa frente a surrogates ML de EDP existentes como la FNO estándar.
- **Revista/Fuente:** CaltechAUTHORS (California Institute of Technology)
- **DOI:** https://doi.org/10.48550/arxiv.2207.05209
- **APA:** Li, Z., Huang, D. Z., Liu, B., & Anandkumar, A. (2022). Fourier Neural Operator with Learned Deformations for PDEs on General Geometries. *CaltechAUTHORS (California Institute of Technology)*. https://doi.org/10.48550/arxiv.2207.05209
- **IEEE:** Z. Li, D. Z. Huang, B. Liu, and A. Anandkumar, "Fourier Neural Operator with Learned Deformations for PDEs on General Geometries," *CaltechAUTHORS (California Institute of Technology)*, 2022, doi: 10.48550/arxiv.2207.05209.

## 3. Multifidelity deep neural operators for efficient learning of partial differential equations with application to fast inverse design of nanoscale heat transport
- **Autores:** Lu Lu, Raphaël Pestourie, Steven G. Johnson, Giuseppe Romano
- **Fecha:** 2022
- **Objetivo:** Reducir la cantidad de datos de alta fidelidad que exige el entrenamiento de operadores neuronales mediante aprendizaje multifidelidad.
- **Metodología:** DeepONet multifidelidad formado por dos DeepONets estándar acoplados mediante aprendizaje residual y aumentación de entradas. Se aplica al aprendizaje de la ecuación de transporte de Boltzmann de fonones (BTE), marco de cálculo del transporte de calor a nanoescala, y se combina con algoritmo genético u optimización topológica para construir un solver rápido de diseño inverso.
- **Datos:** No especificado en el resumen (datos multifidelidad de la BTE; no se informan geometrías, número de muestras ni rangos de parámetros).
- **Conclusión:** El DeepONet multifidelidad reduce los datos de alta fidelidad necesarios y logra un error un orden de magnitud menor con la misma cantidad de datos de alta fidelidad, habilitando un solver rápido para el diseño inverso de problemas de BTE.
- **Revista/Fuente:** Physical Review Research
- **DOI:** https://doi.org/10.1103/physrevresearch.4.023210
- **APA:** Lu, L., Pestourie, R., Johnson, S. G., & Romano, G. (2022). Multifidelity deep neural operators for efficient learning of partial differential equations with application to fast inverse design of nanoscale heat transport. *Physical Review Research*. https://doi.org/10.1103/physrevresearch.4.023210
- **IEEE:** L. Lu, R. Pestourie, S. G. Johnson, and G. Romano, "Multifidelity deep neural operators for efficient learning of partial differential equations with application to fast inverse design of nanoscale heat transport," *Physical Review Research*, 2022, doi: 10.1103/physrevresearch.4.023210.

## 4. Physics-informed graph convolutional neural network for modeling fluid flow and heat convection
- **Autores:** Jiang-Zhou Peng, Yue Hua, Yu-Bai Li, Zhihua Chen, Wei-Tao Wu, Nadine Aubry
- **Fecha:** 2023
- **Objetivo:** Introducir un surrogate para campos bidimensionales adaptativos de convección térmica estacionaria que supere las limitaciones de los marcos tradicionales: exigencia de datos abundantes, pérdida de precisión por preprocesado pixelado e imprecisión cerca de los bordes.
- **Metodología:** Marco compuesto por una red convolucional de grafos (GCN) como módulo de predicción, que considera la influencia mutua entre nodos no estructurados y sus vecinos, y una PINN como módulo de restricción física que incorpora la ecuación de gobierno de la convección en la función de pérdida. Se analiza la adaptabilidad geométrica del caso de cilindro simple al de doble cilindro y el efecto del número de puntos de muestreo, comparando con un modelo puramente data-driven.
- **Datos:** 20 datos de entrenamiento; casos de cilindro simple y de doble cilindro; malla y rangos de Re no especificados en el resumen.
- **Conclusión:** Con solo 20 datos de entrenamiento el error medio es inferior al 1% en velocidad y al 0,6% en temperatura para el cilindro simple, e inferior al 2% y al 1% para el doble cilindro, frente al 9,4% y 6,4% del GCN puramente data-driven en ese mismo caso.
- **Revista/Fuente:** Physics of Fluids
- **DOI:** https://doi.org/10.1063/5.0161114
- **APA:** Peng, J.-Z., Hua, Y., Li, Y.-B., Chen, Z., Wu, W.-T., & Aubry, N. (2023). Physics-informed graph convolutional neural network for modeling fluid flow and heat convection. *Physics of Fluids*. https://doi.org/10.1063/5.0161114
- **IEEE:** J.-Z. Peng, Y. Hua, Y.-B. Li, Z. Chen, W.-T. Wu, and N. Aubry, "Physics-informed graph convolutional neural network for modeling fluid flow and heat convection," *Physics of Fluids*, 2023, doi: 10.1063/5.0161114.

## 5. Physics-informed graph neural network based on the finite volume method for steady incompressible laminar convective heat transfer
- **Autores:** Haiming Zhang, Xin-Lin Xia, Ze Wu, Xiaolei Li
- **Fecha:** 2025
- **Objetivo:** Proponer FVGP-Net, una red neuronal de grafos informada por física basada en el método de volúmenes finitos, para el entrenamiento no supervisado y la predicción de problemas estacionarios de convección laminar incompresible.
- **Metodología:** Los datos de malla generados por el método de volúmenes finitos (FVM) se convierten en datos de grafo preservando la topología, de modo que una red convolucional de grafos agrega información y captura rasgos locales y globales del flujo. Las leyes físicas se incorporan directamente en la función de pérdida sin depender de datos de entrenamiento, y la diferenciación automática se sustituye por diferenciación numérica basada en FVM; las condiciones de contorno se tratan conforme al FVM.
- **Datos:** No especificado en el resumen (casos de prueba representativos; no se informan mallas, rangos de Re ni número de muestras).
- **Conclusión:** FVGP-Net hereda las propiedades de conservación del FVM y mejora la precisión de predicción de velocidad en convección térmica un 70,03% frente a las PINN tradicionales; además, el transfer learning acelera el entrenamiento aproximadamente un 70% respecto a la inicialización Xavier.
- **Revista/Fuente:** Physics of Fluids
- **DOI:** https://doi.org/10.1063/5.0250663
- **APA:** Zhang, H., Xia, X.-L., Wu, Z., & Li, X. (2025). Physics-informed graph neural network based on the finite volume method for steady incompressible laminar convective heat transfer. *Physics of Fluids*. https://doi.org/10.1063/5.0250663
- **IEEE:** H. Zhang, X.-L. Xia, Z. Wu, and X. Li, "Physics-informed graph neural network based on the finite volume method for steady incompressible laminar convective heat transfer," *Physics of Fluids*, 2025, doi: 10.1063/5.0250663.

## 6. Advancing graph neural network architecture for fluid flow and heat transfer surrogate modeling: Variable boundary conditions and geometry
- **Autores:** Vladislav Travnikov, Ivan Plokhikh, Rustam I. Mullyadzhanov
- **Fecha:** 2024
- **Objetivo:** Mejorar la precisión de los surrogates GNN en dominios computacionales grandes, donde el campo receptivo limitado y las interacciones globales de largo alcance entre nodos degradan el desempeño.
- **Metodología:** Modificación de la arquitectura GNN sobre mallas no estructuradas, validada en flujo bidimensional estacionario alrededor de un cuerpo romo en un canal y en la transferencia de calor correspondiente, con cuerpos de formas generadas aleatoriamente y diversas condiciones de contorno.
- **Datos:** Cuerpos romos de formas aleatorias y varias condiciones de contorno; malla, rangos de Re y número de muestras no especificados en el resumen.
- **Conclusión:** La modificación mejora la precisión por un factor de 3 sin un aumento significativo del coste computacional y mantiene un desempeño robusto con datos fuera de dominio, como el flujo sobre un perfil aerodinámico a distintos ángulos de ataque.
- **Revista/Fuente:** Physics of Fluids
- **DOI:** https://doi.org/10.1063/5.0234960
- **APA:** Travnikov, V., Plokhikh, I., & Mullyadzhanov, R. I. (2024). Advancing graph neural network architecture for fluid flow and heat transfer surrogate modeling: Variable boundary conditions and geometry. *Physics of Fluids*. https://doi.org/10.1063/5.0234960
- **IEEE:** V. Travnikov, I. Plokhikh, and R. I. Mullyadzhanov, "Advancing graph neural network architecture for fluid flow and heat transfer surrogate modeling: Variable boundary conditions and geometry," *Physics of Fluids*, 2024, doi: 10.1063/5.0234960.

## 7. Machine learning surrogate modeling toward the design of lattice-structured heat sinks fabricated by additive manufacturing
- **Autores:** Asuka Suzuki, Hideto Nakatani, Makoto Kobashi
- **Fecha:** 2023
- **Objetivo:** Identificar las características estructurales que dominan la transferencia de calor y la pérdida de presión en disipadores de celosía fabricados por fabricación aditiva, y construir un surrogate que las relacione con el desempeño.
- **Metodología:** Surrogate de red neuronal alimentado por once parámetros estructurales agrupados en tres familias (área, diámetro hidráulico y trayectoria efectiva de flujo), entrenado para predecir las propiedades calculadas por CFD. La importancia de variables por random forest se usa para seleccionar los rasgos necesarios y suficientes.
- **Datos:** Once parámetros estructurales reducidos a cuatro; geometrías de celosía fabricadas por fabricación aditiva de metal; número de muestras y condiciones de flujo no especificados en el resumen.
- **Conclusión:** Con solo los cuatro parámetros seleccionados, que describen el cuello de botella en la trayectoria del flujo, el área superficial y las estructuras intrincadas, el modelo conserva una alta capacidad predictiva; una celosía adecuadamente intrincada mejora la transferencia de calor y reduce la pérdida de presión frente a una celosía simple.
- **Revista/Fuente:** Materials & Design
- **DOI:** https://doi.org/10.1016/j.matdes.2023.111969
- **APA:** Suzuki, A., Nakatani, H., & Kobashi, M. (2023). Machine learning surrogate modeling toward the design of lattice-structured heat sinks fabricated by additive manufacturing. *Materials & Design*. https://doi.org/10.1016/j.matdes.2023.111969
- **IEEE:** A. Suzuki, H. Nakatani, and M. Kobashi, "Machine learning surrogate modeling toward the design of lattice-structured heat sinks fabricated by additive manufacturing," *Materials & Design*, 2023, doi: 10.1016/j.matdes.2023.111969.

## 8. Heat transfer optimisation using novel biomorphic pin-fin heat sinks: An integrated approach via design for manufacturing, numerical simulation, and machine learning
- **Autores:** Mohammad Harris, Hongwei Wu, Anastassia Angelopoulou, Wenbin Zhang, Zhuohuan Hu, Yongqi Xie
- **Fecha:** 2024
- **Objetivo:** Investigar el desempeño térmico y las características del flujo de novedosas aletas biomórficas tipo escutoide con volúmenes y geometrías de punta variables.
- **Metodología:** Cuatro diseños híbridos simulados numéricamente con CFD y evaluados combinando simulación, datos experimentales y machine learning; seis modelos de ML predicen el coeficiente de transferencia de calor (HTC) usando volumen y área superficial como variables clave.
- **Datos:** Cuatro diseños híbridos de aletas escutoides; Re de 5500 a 13 500; malla y número de muestras no especificados en el resumen.
- **Conclusión:** Las nuevas aletas ahorran entre 6,3% y 14,3% de volumen y material, pero producen alrededor de 1,5 a 1,7 veces más transferencia de calor que las aletas cuadradas o rectangulares convencionales; los seis modelos de ML predicen el HTC con un MAPE inferior al 5%.
- **Revista/Fuente:** Thermal Science and Engineering Progress
- **DOI:** https://doi.org/10.1016/j.tsep.2024.102606
- **APA:** Harris, M., Wu, H., Angelopoulou, A., Zhang, W., Hu, Z., & Xie, Y. (2024). Heat transfer optimisation using novel biomorphic pin-fin heat sinks: An integrated approach via design for manufacturing, numerical simulation, and machine learning. *Thermal Science and Engineering Progress*. https://doi.org/10.1016/j.tsep.2024.102606
- **IEEE:** M. Harris, H. Wu, A. Angelopoulou, W. Zhang, Z. Hu, and Y. Xie, "Heat transfer optimisation using novel biomorphic pin-fin heat sinks: An integrated approach via design for manufacturing, numerical simulation, and machine learning," *Thermal Science and Engineering Progress*, 2024, doi: 10.1016/j.tsep.2024.102606.

## 9. A novel case of honeycomb shaped pin fin heat sink: CFD-data driven machine learning models for thermal performance prediction
- **Autores:** Kazi Masuk Elahi, Nabil Mohammad Chowdhury, Mohammad Rejaul Haque, Md Mamunur Rashid, Md Meraj Hossain, Tahmid Sadi
- **Fecha:** 2024
- **Objetivo:** Explorar un disipador de aletas de forma de panal y predecir su desempeño térmico con modelos de machine learning alimentados por datos de CFD.
- **Metodología:** Simulación tridimensional de flujo incompresible y transferencia de calor con el modelo de turbulencia k-ε estándar. Se emplean ANN, regresión lineal múltiple (MLR), XGBR y LGBMR para predecir el factor de desempeño hidrotérmico (HTPF), el número de Nusselt (Nu) y la caída de presión (ΔP), implementados en Keras y Sklearn.
- **Datos:** Re de 8547 a 21 367; aletas de 1,5 mm de lado con arreglo de paso S = 25 × 25; material compuesto Cu-Diamante; número de muestras no especificado en el resumen.
- **Conclusión:** El Nu aumenta un 171% a Re = 21 367 y el HTPF llega a 3,304, siendo 200% mayor que la línea base a Re = 8547; XGBR y MLR alcanzan R² de 0,977 y 0,924 para HTPF, 0,979 para Nu y 0,999 para ΔP, con MRE entre 0,3% y 3,9%.
- **Revista/Fuente:** Case Studies in Thermal Engineering
- **DOI:** https://doi.org/10.1016/j.csite.2024.105088
- **APA:** Elahi, K. M., Chowdhury, N. M., Haque, M. R., Rashid, M. M., Hossain, M. M., & Sadi, T. (2024). A novel case of honeycomb shaped pin fin heat sink: CFD-data driven machine learning models for thermal performance prediction. *Case Studies in Thermal Engineering*. https://doi.org/10.1016/j.csite.2024.105088
- **IEEE:** K. M. Elahi, N. M. Chowdhury, M. R. Haque, M. M. Rashid, M. M. Hossain, and T. Sadi, "A novel case of honeycomb shaped pin fin heat sink: CFD-data driven machine learning models for thermal performance prediction," *Case Studies in Thermal Engineering*, 2024, doi: 10.1016/j.csite.2024.105088.

## 10. Multimodal machine learning for predicting heat transfer characteristics in micro-pin fin heat sinks
- **Autores:** Haeun Lee, Geonhee Lee, Kiwan Kim, Daeyoung Kong, Hyoungsoon Lee
- **Fecha:** 2024
- **Objetivo:** Predecir las características de transferencia de calor en disipadores de microaletas bajo condiciones de ebullición, donde la complejidad geométrica y la diversidad operativa impiden disponer de correlaciones o modelos teóricos.
- **Metodología:** Enfoque multimodal de machine learning que combina imágenes de los patrones de ebullición del flujo bifásico con información de la forma geométrica y de las condiciones de operación. Se comparan XGBoost, LightGBM, perceptrón multicapa (MLP) y ML multimodal, con el error porcentual absoluto medio (MAPE) como métrica.
- **Datos:** 155 tipos de datos experimentales de ebullición con el fluido dieléctrico FC-72 en dos formas de microaletas grabadas directamente sobre silicio; geometrías y condiciones no detalladas en el resumen.
- **Conclusión:** El enfoque multimodal predice la distribución espacial de temperatura mejor que los árboles de decisión y el MLP, con un MAPE de 1,81% para la temperatura máxima y 0,84% para la media, frente a 2,54% y 1,77% del MLP entrenado sin imágenes.
- **Revista/Fuente:** Case Studies in Thermal Engineering
- **DOI:** https://doi.org/10.1016/j.csite.2024.104331
- **APA:** Lee, H., Lee, G., Kim, K., Kong, D., & Lee, H. (2024). Multimodal machine learning for predicting heat transfer characteristics in micro-pin fin heat sinks. *Case Studies in Thermal Engineering*. https://doi.org/10.1016/j.csite.2024.104331
- **IEEE:** H. Lee, G. Lee, K. Kim, D. Kong, and H. Lee, "Multimodal machine learning for predicting heat transfer characteristics in micro-pin fin heat sinks," *Case Studies in Thermal Engineering*, 2024, doi: 10.1016/j.csite.2024.104331.

## 11. Assessing thermohydraulic performance in novel micro pin-fin heat sinks: A synergistic experimental, agile manufacturing, and machine learning approach
- **Autores:** Mohammad Harris, Hamza Babar, Hongwei Wu
- **Fecha:** 2024
- **Objetivo:** Evaluar el desempeño termohidráulico de nuevas aletas biomórficas y optimizar su diseño combinando manufactura ágil y machine learning.
- **Metodología:** Evaluación experimental de cuatro configuraciones híbridas de aletas con diferentes rasgos geométricos, midiendo número de Nusselt, resistencia térmica y caída de presión. Los modelos de ML (XGBoost, Random Forest y regresión polinómica entre los evaluados) predicen el Nu usando los números de Reynolds y Prandtl como variables clave, y se desarrollan nuevas correlaciones empíricas para los diseños híbridos.
- **Datos:** Cuatro configuraciones híbridas de aletas; Re de 101 a 507; potencias de 150 W y 250 W.
- **Conclusión:** Se observa una mejora de la transferencia de calor de 25% a 45% frente a los diseños tradicionales, incluso a bajos Re y consumos energéticos; los modelos de ML alcanzan un MAPE inferior al 3,5% y un R² superior a 0,95.
- **Revista/Fuente:** International Journal of Heat and Mass Transfer
- **DOI:** https://doi.org/10.1016/j.ijheatmasstransfer.2024.126581
- **APA:** Harris, M., Babar, H., & Wu, H. (2024). Assessing thermohydraulic performance in novel micro pin-fin heat sinks: A synergistic experimental, agile manufacturing, and machine learning approach. *International Journal of Heat and Mass Transfer*. https://doi.org/10.1016/j.ijheatmasstransfer.2024.126581
- **IEEE:** M. Harris, H. Babar, and H. Wu, "Assessing thermohydraulic performance in novel micro pin-fin heat sinks: A synergistic experimental, agile manufacturing, and machine learning approach," *International Journal of Heat and Mass Transfer*, 2024, doi: 10.1016/j.ijheatmasstransfer.2024.126581.

## 12. Machine learning approach to predict heat transfer and fluid flow characteristics of integrated pin fin-metal foam heat sink
- **Autores:** Amitav Tikadar, Satish Kumar
- **Fecha:** 2023
- **Objetivo:** Determinar configuraciones óptimas de disipadores integrados de aletas y espuma metálica (PF-MF) en régimen laminar que maximicen el desempeño térmico con una penalización mínima de potencia de bombeo.
- **Metodología:** Marco de optimización multiparámetro y multiobjetivo con surrogate de ML; se comparan random forest, extreme gradient boosting, regresión de vectores de soporte y redes neuronales artificiales (ANN) para seleccionar el mejor surrogate. La evaluación térmica e hidráulica se realiza con un modelo CFD/HT tridimensional de alta fidelidad que alimenta el entrenamiento, y el modelo ganador se acopla a un optimizador genético.
- **Datos:** Siete parámetros de diseño: diámetro (D), altura (h), paso longitudinal, paso transversal, densidad de poros (ω), porosidad (ε) y número de Reynolds; geometrías PF-MF; número de muestras no especificado en el resumen.
- **Conclusión:** La ANN supera a los demás modelos y, acoplada al algoritmo genético, produce layouts que mejoran el desempeño termohidráulico global en aproximadamente 19%–35% frente al mejor layout del espacio de entrada empleado.
- **Revista/Fuente:** Numerical Heat Transfer Part B Fundamentals
- **DOI:** https://doi.org/10.1080/10407790.2023.2266772
- **APA:** Tikadar, A., & Kumar, S. (2023). Machine learning approach to predict heat transfer and fluid flow characteristics of integrated pin fin-metal foam heat sink. *Numerical Heat Transfer Part B Fundamentals*. https://doi.org/10.1080/10407790.2023.2266772
- **IEEE:** A. Tikadar and S. Kumar, "Machine learning approach to predict heat transfer and fluid flow characteristics of integrated pin fin-metal foam heat sink," *Numerical Heat Transfer Part B Fundamentals*, 2023, doi: 10.1080/10407790.2023.2266772.

## 13. Multi-objective optimization of porous microchannel heat sinks with a novel T-shaped configuration based on machine learning
- **Autores:** Xin Li, Kun Yang, Kambiz Vafai
- **Fecha:** 2025
- **Objetivo:** Proponer una configuración en T para microcanales porosos y optimizar de forma multiobjetivo su desempeño térmico e hidráulico.
- **Metodología:** Análisis paramétrico de los parámetros de diseño; se emplean diseño de experimentos y un modelo de red neuronal PSO-BP para predecir rápida y precisamente el flujo y la transferencia de calor, y NSGA-II para la optimización multiobjetivo de las variables de configuración.
- **Datos:** Configuración en T con razón de llenado 0,5; las configuraciones totalmente llena, parcialmente llena y sándwich aparecen como casos límite; número de muestras no especificado en el resumen.
- **Conclusión:** El criterio de evaluación de desempeño se incrementa hasta 43,66% frente a la configuración parcialmente llena y hasta 18,22% frente a la sándwich cuando la razón de llenado es 0,5; la optimización revela compromisos entre desempeño térmico y pérdidas hidráulicas.
- **Revista/Fuente:** Journal of Applied Physics
- **DOI:** https://doi.org/10.1063/5.0278796
- **APA:** Li, X., Yang, K., & Vafai, K. (2025). Multi-objective optimization of porous microchannel heat sinks with a novel T-shaped configuration based on machine learning. *Journal of Applied Physics*. https://doi.org/10.1063/5.0278796
- **IEEE:** X. Li, K. Yang, and K. Vafai, "Multi-objective optimization of porous microchannel heat sinks with a novel T-shaped configuration based on machine learning," *Journal of Applied Physics*, 2025, doi: 10.1063/5.0278796.

## 14. Optimal design of aircraft thermal systems and their heat exchangers leveraging a data-driven surrogate model
- **Autores:** Fabio Beltrame, Piero Colonna, Carlo De Servi
- **Fecha:** 2025
- **Objetivo:** Desarrollar una metodología sistemática para optimizar sistemas térmicos aeronáuticos integrando el dimensionado de sus intercambiadores de calor en el diseño del ciclo.
- **Metodología:** Se comparan tres estrategias: optimizar solo los parámetros del ciclo dimensionando el intercambiador con geometrías fijadas a priori; optimizar de forma concurrente el ciclo y el condensador; y usar un surrogate data-driven del condensador, construido con conjuntos de diseños Pareto-óptimos en el espacio objetivo de peso y caídas de presión, para predecir la geometría óptima en función de las condiciones termodinámicas.
- **Datos:** Dos casos de estudio con ciclos ORC supercríticos que usan ciclopentano: una unidad de potencia auxiliar de ciclo combinado (CC-APU) y un turboshaft de ciclo combinado (CC-TS); conjuntos de diseños Pareto-óptimos de intercambiadores.
- **Conclusión:** Los diseños CC-APU obtenidos con optimización integrada son hasta 15% más ligeros para la misma potencia neta; la desviación relativa entre el frente de Pareto del surrogate y el de la optimización integrada es de 1% a 2,9%, y la reducción del tiempo computacional llega a 200%.
- **Revista/Fuente:** International Journal of Heat and Mass Transfer
- **DOI:** https://doi.org/10.1016/j.ijheatmasstransfer.2025.127502
- **APA:** Beltrame, F., Colonna, P., & De Servi, C. (2025). Optimal design of aircraft thermal systems and their heat exchangers leveraging a data-driven surrogate model. *International Journal of Heat and Mass Transfer*. https://doi.org/10.1016/j.ijheatmasstransfer.2025.127502
- **IEEE:** F. Beltrame, P. Colonna, and C. De Servi, "Optimal design of aircraft thermal systems and their heat exchangers leveraging a data-driven surrogate model," *International Journal of Heat and Mass Transfer*, 2025, doi: 10.1016/j.ijheatmasstransfer.2025.127502.

## 15. Heat Exchanger Surrogates for a Vapor Compression System
- **Autores:** Nasrulloh Ratu Bagus Satrio Loka, Nicolás Ablanque Mejía, Santiago Torras, Sriram Karthik Gurumurthy, Antonello Monti, Joaquim Rigola, C. Oliet, Ivo Couckuyt, Tom Dhaene
- **Fecha:** 2023
- **Objetivo:** Desarrollar modelos surrogate integrados de intercambiadores de calor para un sistema de compresión de vapor modelado en Modelica, dados los elevados costes computacionales de los simuladores.
- **Metodología:** Surrogates de estado estacionario basados en un modelo físico eficiente calibrado con datos de referencia de un simulador más avanzado; ese modelo calibrado genera los datos de entrenamiento y prueba para desarrollar surrogates de proceso gaussiano (GP) y perceptrón multicapa (MLP), con optimización de hiperparámetros para las topologías MLP.
- **Datos:** Datos de entrenamiento y prueba generados por el modelo físico calibrado; número de muestras no especificado en el resumen.
- **Conclusión:** Los GP son muy precisos para salidas de comportamiento suave y destacan por su eficiencia de datos frente a los MLP, mientras que los MLP capturan comportamientos más complejos; el surrogate, rápido y compacto, se integra en Modelica/Dymola y se combina directamente con el modelo físico del intercambiador.
- **Revista/Fuente:** Linköping electronic conference proceedings
- **DOI:** https://doi.org/10.3384/ecp204599
- **APA:** Loka, N. R. B. S., Ablanque Mejía, N., Torras, S., Gurumurthy, S. K., Monti, A., Rigola, J., Oliet, C., Couckuyt, I., & Dhaene, T. (2023). Heat Exchanger Surrogates for a Vapor Compression System. *Linköping electronic conference proceedings*. https://doi.org/10.3384/ecp204599
- **IEEE:** N. R. B. S. Loka, N. Ablanque Mejía, S. Torras, S. K. Gurumurthy, A. Monti, J. Rigola, C. Oliet, I. Couckuyt, and T. Dhaene, "Heat Exchanger Surrogates for a Vapor Compression System," *Linköping electronic conference proceedings*, 2023, doi: 10.3384/ecp204599.

## 16. Investigation on thermal-hydraulic performance prediction of a new parallel-flow shell and tube heat exchanger with different surrogate models
- **Autores:** Xinghua Fu, Youqiang Wang, Chulin Yu, Haiqing Zhang, Jin Wang, Bingjun Gao
- **Fecha:** 2020
- **Objetivo:** Investigar el desempeño termohidráulico de un nuevo intercambiador de carcasa y tubos de flujo paralelo con serpentín de sección transversal equilátera (HCBetwc-STHX) en régimen turbulento y comparar modelos surrogate para predecirlo.
- **Metodología:** Se establecen y comparan cuatro modelos surrogate distintos —CFM, función de base radial combinada con red neuronal artificial (RBF+ANN), Kriging y metodología de superficie de respuesta (RSM)— para predecir el desempeño termohidráulico, ilustrando sus ventajas y limitaciones.
- **Datos:** Régimen turbulento; relaciones Nu_etwc/Nu_RRB en el rango 1,1638–1,855 y f_etwc/f_RRB en 4,078–16,062; geometría y número de muestras no especificados en el resumen.
- **Conclusión:** El CFM presenta la menor precisión, mientras que RBF+ANN y el modelo Kriging alcanzan la mayor; la RSM logra un buen equilibrio entre precisión y coste, y se presenta un procedimiento general de análisis con bajo coste y alta precisión.
- **Revista/Fuente:** Open Physics
- **DOI:** https://doi.org/10.1515/phys-2020-0218
- **APA:** Fu, X., Wang, Y., Yu, C., Zhang, H., Wang, J., & Gao, B. (2020). Investigation on thermal-hydraulic performance prediction of a new parallel-flow shell and tube heat exchanger with different surrogate models. *Open Physics*. https://doi.org/10.1515/phys-2020-0218
- **IEEE:** X. Fu, Y. Wang, C. Yu, H. Zhang, J. Wang, and B. Gao, "Investigation on thermal-hydraulic performance prediction of a new parallel-flow shell and tube heat exchanger with different surrogate models," *Open Physics*, 2020, doi: 10.1515/phys-2020-0218.

## 17. Inverse thermal design method for heat exchangers via digital twin model integrating deep learning surrogates with local thermal resistance evaluation
- **Autores:** Shihong Ma, Weifeng Tang, Xiquan Zhang, Wenxiao Chu, Qiuwang Wang
- **Fecha:** 2026
- **Objetivo:** Proponer un método de diseño térmico inverso para intercambiadores de placas y aletas (PFHE) que integra gemelo digital, aprendizaje profundo y algoritmo de inversión, con la resistencia térmica local como criterio de evaluación.
- **Metodología:** Metodología completa de diseño inverso que incluye construcción y expansión de la base de datos mediante gemelo digital y generación de mapeos con una red neuronal convolucional (CNN); se optimizan el paso de aleta y la distancia escalonada en PFHE de flujo cruzado.
- **Datos:** PFHE de flujo cruzado; 2000 iteraciones de entrenamiento; geometría y número de muestras no especificados en el resumen.
- **Conclusión:** Tras 2000 iteraciones el coeficiente de determinación R² supera 0,99 con un error máximo inferior al 2%; la estructura optimizada alcanza una resistencia térmica de 0,047 K·W⁻¹ y reduce la resistencia térmica total un 7,4% con la misma área y resistencia al flujo, y la resistencia al flujo un 12,5% a igual resistencia térmica.
- **Revista/Fuente:** Fundamental Research
- **DOI:** https://doi.org/10.1016/j.fmre.2026.04.002
- **APA:** Ma, S., Tang, W., Zhang, X., Chu, W., & Wang, Q. (2026). Inverse thermal design method for heat exchangers via digital twin model integrating deep learning surrogates with local thermal resistance evaluation. *Fundamental Research*. https://doi.org/10.1016/j.fmre.2026.04.002
- **IEEE:** S. Ma, W. Tang, X. Zhang, W. Chu, and Q. Wang, "Inverse thermal design method for heat exchangers via digital twin model integrating deep learning surrogates with local thermal resistance evaluation," *Fundamental Research*, 2026, doi: 10.1016/j.fmre.2026.04.002.

## 18. Neural net-based surrogate square pin fin correlations for thermal-fluid design optimization under developing flow conditions
- **Autores:** Saeel S. Pai, Justin A. Weibel
- **Fecha:** 2023
- **Objetivo:** Desarrollar correlaciones robustas de factor de fricción (f) y número de Nusselt (Nu) para flujo en desarrollo a través de estructuras de aletas cuadradas microscópicas dispuestas en línea, caso no cubierto por las correlaciones disponibles.
- **Metodología:** Surrogates basados en redes neuronales artificiales (ANN) entrenados con datos simulados numéricamente usando agua como fluido de trabajo, que ofrecen correlaciones continuas y derivables para optimización de diseño. Las salidas de las ANN se inspeccionan para proponer nuevas correlaciones analíticas de las longitudes de entrada hidrodinámica y térmica, y se aplican relaciones de escala dependientes del número de Prandtl para otros fluidos.
- **Datos:** Arreglos de aletas cuadradas microscópicas en línea; agua como fluido; número de muestras, malla y rangos de Re no especificados en el resumen.
- **Conclusión:** Los modelos predicen f y Nu con una coincidencia casi exacta tanto en los datos de entrenamiento como en datos de prueba no vistos, y son utilizables para fluidos distintos del agua mediante escalado basado en Pr.
- **Revista/Fuente:** Numerical Heat Transfer Part B Fundamentals
- **DOI:** https://doi.org/10.1080/10407790.2023.2267173
- **APA:** Pai, S. S., & Weibel, J. A. (2023). Neural net-based surrogate square pin fin correlations for thermal-fluid design optimization under developing flow conditions. *Numerical Heat Transfer Part B Fundamentals*. https://doi.org/10.1080/10407790.2023.2267173
- **IEEE:** S. S. Pai and J. A. Weibel, "Neural net-based surrogate square pin fin correlations for thermal-fluid design optimization under developing flow conditions," *Numerical Heat Transfer Part B Fundamentals*, 2023, doi: 10.1080/10407790.2023.2267173.

## 19. Physically interpretable surrogate modeling of thermal fields in electronics cooling using combined proper orthogonal decomposition and neural networks
- **Autores:** Daniel Curl, Han Hu
- **Fecha:** 2026
- **Objetivo:** Establecer un surrogate POD-NN interpretable físicamente para predecir campos térmicos bidimensionales en una placa fría de doble chip refrigerada por líquido, con vistas a usarlo en optimización multiobjetivo y gemelos digitales.
- **Metodología:** Redes neuronales combinadas con descomposición ortogonal propia (POD) que restringen las predicciones a los modos dominantes; se realiza una descomposición del error que cuantifica las contribuciones del truncamiento POD y de la regresión NN, y un análisis de correlación de Pearson que vincula los cuatro coeficientes POD con rasgos térmicos identificables.
- **Datos:** Placa fría de doble chip refrigerada por líquido; campos térmicos 2D; número de simulaciones CFD y tamaños de dataset no especificados en el resumen.
- **Conclusión:** El modelo logra un speedup por muestra frente al CFD que va de aproximadamente 10^3× en inferencia individual a más de 10^6× con lotes grandes, y el suelo de error por truncamiento POD define su techo de precisión.
- **Revista/Fuente:** AI Thermal Fluids
- **DOI:** https://doi.org/10.1016/j.aitf.2026.100040
- **APA:** Curl, D., & Hu, H. (2026). Physically interpretable surrogate modeling of thermal fields in electronics cooling using combined proper orthogonal decomposition and neural networks. *AI Thermal Fluids*. https://doi.org/10.1016/j.aitf.2026.100040
- **IEEE:** D. Curl and H. Hu, "Physically interpretable surrogate modeling of thermal fields in electronics cooling using combined proper orthogonal decomposition and neural networks," *AI Thermal Fluids*, 2026, doi: 10.1016/j.aitf.2026.100040.

## 20. Surrogate Thermal Model for Power Electronic Modules using Artificial Neural Network
- **Autores:** Zhigen Xu, Yuan Gao, Xin Wang, Xiaoyu Tao, Qingui Xu
- **Fecha:** 2019
- **Objetivo:** Proponer un modelo surrogate asistido por machine learning que prediga el desempeño térmico de módulos de electrónica de potencia, evitando el tiempo que exige determinar la respuesta térmica a una potencia de entrada dada.
- **Metodología:** El algoritmo GMRES se emplea para procesar los modelos térmicos por su eficiencia; sobre esa base se entrena una red neuronal artificial (ANN) dedicada con datos de simulación que mapea la temperatura del módulo y la potencia de entrada en el dominio del tiempo. La validación cruzada se usa para seleccionar la estructura de neuronas y evaluar el desempeño de los candidatos.
- **Datos:** Datos de simulación generados por las ecuaciones térmicas del módulo; geometría y número de muestras no especificados en el resumen.
- **Conclusión:** Los datos del surrogate entrenado se comparan con los datos de simulación precisos tras la validación cruzada de la ANN; el resumen no reporta métricas numéricas de error.
- **Revista/Fuente:** Annual Conference of the IEEE Industrial Electronics Society (IECON)
- **DOI:** https://doi.org/10.1109/iecon.2019.8927494
- **APA:** Xu, Z., Gao, Y., Wang, X., Tao, X., & Xu, Q. (2019). Surrogate Thermal Model for Power Electronic Modules using Artificial Neural Network. *Annual Conference of the IEEE Industrial Electronics Society (IECON)*. https://doi.org/10.1109/iecon.2019.8927494
- **IEEE:** Z. Xu, Y. Gao, X. Wang, X. Tao, and Q. Xu, "Surrogate Thermal Model for Power Electronic Modules using Artificial Neural Network," *Annual Conference of the IEEE Industrial Electronics Society (IECON)*, 2019, doi: 10.1109/iecon.2019.8927494.

## 21. AB-UPT: Scaling Neural CFD Surrogates for High-Fidelity Automotive Aerodynamics Simulations via Anchored-Branched Universal Physics Transformers
- **Autores:** Benedikt Alkin, Maurits Bleeker, Richard Kurle, Tobias Kronlachner, Reinhard Sonnleitner, Matthias Dorfer, J. Brandstetter
- **Fecha:** 2025
- **Objetivo:** Escalar los surrogates neuronales de CFD a simulaciones aerodinámicas automotrices de alta fidelidad con mallas volumétricas de hasta cientos de millones de celdas.
- **Metodología:** AB-UPT, esquema con operadores multi-rama que desacoplan la codificación de la geometría y la tarea de predicción; la simulación se realiza en un espacio latente de baja dimensión acoplado a decodificadores de campo neuronal anclados, y se impone consistencia física mediante una formulación libre de divergencia.
- **Datos:** Simulaciones CFD automotrices con mallas de 33 mil a 150 millones de celdas; número de muestras no especificado en el resumen.
- **Conclusión:** Alcanza precisión state-of-the-art en campos de superficie y volumen, se entrena en una sola GPU en menos de un día y predice campos en segundos; además permite simular a partir de la geometría CAD sola, eliminando el mallado CFD en inferencia.
- **Revista/Fuente:** Transactions on machine learning research
- **DOI:** https://doi.org/10.48550/arxiv.2502.09692
- **APA:** Alkin, B., Bleeker, M., Kurle, R., Kronlachner, T., Sonnleitner, R., Dorfer, M., & Brandstetter, J. (2025). AB-UPT: Scaling Neural CFD Surrogates for High-Fidelity Automotive Aerodynamics Simulations via Anchored-Branched Universal Physics Transformers. *Transactions on machine learning research*. https://doi.org/10.48550/arxiv.2502.09692
- **IEEE:** B. Alkin, M. Bleeker, R. Kurle, T. Kronlachner, R. Sonnleitner, M. Dorfer, and J. Brandstetter, "AB-UPT: Scaling Neural CFD Surrogates for High-Fidelity Automotive Aerodynamics Simulations via Anchored-Branched Universal Physics Transformers," *Transactions on machine learning research*, 2025, doi: 10.48550/arxiv.2502.09692.

## 22. Rapid CFD Prediction Based on Machine Learning Surrogate Model in Built Environment: A Review
- **Autores:** Rui Mao, Yuer Lan, Linfeng Liang, Tao Yu, Minhao Mu, Wenjun Leng, Zhengwei Long
- **Fecha:** 2025
- **Objetivo:** Revisar los surrogates basados en machine learning para la predicción rápida de campos de flujo mediante CFD en el entorno construido.
- **Metodología:** Revisión de los surrogates tradicionales y, con mayor énfasis, de los basados en ML y en arquitecturas neuronales aplicadas a predecir campos de flujo; se analiza cómo el ML acelera las tres etapas centrales del CFD (preprocesado de malla, resolución numérica y postprocesado y visualización).
- **Datos:** No especificado en el resumen (artículo de revisión, sin dataset propio).
- **Conclusión:** Los surrogates de ML permiten un CFD acoplado eficiente, aunque persisten retos de disponibilidad de datos, acoplamiento multifísico y capacidad de generalización; la mejora de datos guiada por información física y la integración con métodos tradicionales alivian estas limitaciones, y el transfer learning en línea merece más investigación.
- **Revista/Fuente:** Fluids
- **DOI:** https://doi.org/10.3390/fluids10080193
- **APA:** Mao, R., Lan, Y., Liang, L., Yu, T., Mu, M., Leng, W., & Long, Z. (2025). Rapid CFD Prediction Based on Machine Learning Surrogate Model in Built Environment: A Review. *Fluids*. https://doi.org/10.3390/fluids10080193
- **IEEE:** R. Mao, Y. Lan, L. Liang, T. Yu, M. Mu, W. Leng, and Z. Long, "Rapid CFD Prediction Based on Machine Learning Surrogate Model in Built Environment: A Review," *Fluids*, 2025, doi: 10.3390/fluids10080193.

## 23. A deep learning–based surrogate model for spatial-temporal temperature field prediction in subway tunnel fires via CFD simulation
- **Autores:** Zi-Cong Xie, Zhao-Dong Xu, Pan-Pan Gai, Zhi-Heng Xia, Yeshou Xu
- **Fecha:** 2024
- **Objetivo:** Predecir el campo de temperatura espacio-temporal en incendios de túneles de metro para adquirir rápidamente el movimiento del humo y apoyar el control de emergencias y el rescate.
- **Metodología:** Red neuronal de convolución transpuesta (TCNN) con una unidad de proyección adaptativa (AUPU) y un bloque de fusión de atención axial; se construye una base de datos numérica de incendios en túneles de metro mediante CFD.
- **Datos:** 135 escenarios CFD con distintas ubicaciones de incendio, tasas de liberación de calor (HRR) y velocidades de ventilación; geometría del túnel y malla no detalladas en el resumen.
- **Conclusión:** Con la ubicación del incendio, la HRR y la velocidad de ventilación como entradas, el surrogate reproduce el campo de temperatura espacio-temporal con 94% de precisión en 0,034 s.
- **Revista/Fuente:** Journal of dynamic disasters
- **DOI:** https://doi.org/10.1016/j.jdd.2024.100002
- **APA:** Xie, Z.-C., Xu, Z.-D., Gai, P.-P., Xia, Z.-H., & Xu, Y. (2024). A deep learning–based surrogate model for spatial-temporal temperature field prediction in subway tunnel fires via CFD simulation. *Journal of dynamic disasters*. https://doi.org/10.1016/j.jdd.2024.100002
- **IEEE:** Z.-C. Xie, Z.-D. Xu, P.-P. Gai, Z.-H. Xia, and Y. Xu, "A deep learning–based surrogate model for spatial-temporal temperature field prediction in subway tunnel fires via CFD simulation," *Journal of dynamic disasters*, 2024, doi: 10.1016/j.jdd.2024.100002.

## 24. Learning the solution operator of parametric partial differential equations with physics-informed DeepONets
- **Autores:** Sifan Wang, Hanwen Wang, Paris G. Perdikaris
- **Fecha:** 2021
- **Objetivo:** Aprender el operador solución de EDPs paramétricas arbitrarias incluso en ausencia de datos de entrenamiento entrada-salida pareados.
- **Metodología:** DeepONets informados por física (physics-informed DeepONets), un marco de aprendizaje profundo para operadores solución de EDPs; se ilustra su efectividad en varios tipos de EDPs paramétricas y el resumen no reporta métricas numéricas de error.
- **Datos:** No especificado en el resumen (no se informan geometrías, mallas, número de muestras ni rangos de parámetros).
- **Conclusión:** El marco predice rápidamente la solución de diversas EDPs paramétricas hasta tres órdenes de magnitud más rápido que los solvers de EDP convencionales.
- **Revista/Fuente:** Science Advances
- **DOI:** https://doi.org/10.1126/sciadv.abi8605
- **APA:** Wang, S., Wang, H., & Perdikaris, P. G. (2021). Learning the solution operator of parametric partial differential equations with physics-informed DeepONets. *Science Advances*. https://doi.org/10.1126/sciadv.abi8605
- **IEEE:** S. Wang, H. Wang, and P. G. Perdikaris, "Learning the solution operator of parametric partial differential equations with physics-informed DeepONets," *Science Advances*, 2021, doi: 10.1126/sciadv.abi8605.

## 25. Geom-DeepONet: A point-cloud-based deep operator network for field predictions on 3D parameterized geometries
- **Autores:** Junyan He, Seid Korić, Diab Abueidda, Ali Najafi, Iwona Jasiuk
- **Fecha:** 2024
- **Objetivo:** Predecir campos completos sobre un número arbitrario de nodos en geometrías tridimensionales paramétricas variables, capacidad que pocas redes neuronales disponibles ofrecían.
- **Metodología:** Variante de DeepONet denominada Geom-DeepONet que codifica geometrías 3D paramétricas; además de las coordenadas de malla, evalúa la función de distancia con signo de cada nodo y la usa como entrada del trunk, reemplaza las redes feedforward del trunk por SIREN y fusiona branch y trunk mediante producto elemento a elemento. Se compara con PointNet y DeepONet vanilla en un benchmark numérico.
- **Datos:** 2500 diseños de paralelepípedos; simulación por elementos finitos para generar el dataset; mallas con distinto número de nodos y elementos; sin rangos de Re/Ra en el resumen.
- **Conclusión:** Entrena en 2 h en una sola GPU A100 frente a las ~27 h de generación FEM del dataset, y una predicción puede ser más de 10^5 veces más rápida que la simulación FEM implícita correspondiente cuando la malla es grande; además generaliza mejor que DeepONet vanilla ante diseños no vistos.
- **Revista/Fuente:** Computer Methods in Applied Mechanics and Engineering
- **DOI:** https://doi.org/10.1016/j.cma.2024.117130
- **APA:** He, J., Korić, S., Abueidda, D., Najafi, A., & Jasiuk, I. (2024). Geom-DeepONet: A point-cloud-based deep operator network for field predictions on 3D parameterized geometries. *Computer Methods in Applied Mechanics and Engineering*. https://doi.org/10.1016/j.cma.2024.117130
- **IEEE:** J. He, S. Korić, D. Abueidda, A. Najafi, and I. Jasiuk, "Geom-DeepONet: A point-cloud-based deep operator network for field predictions on 3D parameterized geometries," *Computer Methods in Applied Mechanics and Engineering*, 2024, doi: 10.1016/j.cma.2024.117130.

## Tabla resumen

| # | Autor principal (año) | Enfoque (3–5 palabras) | Hallazgo clave (máx. 12 palabras) | DOI |
|---|---|---|---|---|
| 1 | Li (2021) | FNO en espacio de Fourier | Hasta 3 órdenes de magnitud más rápido; superresolución zero-shot | https://doi.org/10.48550/arxiv.2010.08895 |
| 2 | Li (2022) | geo-FNO con deformaciones aprendidas | 10^5× más rápido y el doble de preciso que FNO estándar | https://doi.org/10.48550/arxiv.2207.05209 |
| 3 | Lu (2022) | DeepONet multifidelidad | Error un orden de magnitud menor con igual dato de alta fidelidad | https://doi.org/10.1103/physrevresearch.4.023210 |
| 4 | Peng (2023) | GCN informada por física | Error <1% en velocidad con solo 20 datos | https://doi.org/10.1063/5.0161114 |
| 5 | Zhang (2025) | GNN con volúmenes finitos | Precisión de velocidad +70,03% frente a PINNs tradicionales | https://doi.org/10.1063/5.0250663 |
| 6 | Travnikov (2024) | GNN con campo receptivo ampliado | Precisión ×3 sin aumentar significativamente el coste computacional | https://doi.org/10.1063/5.0234960 |
| 7 | Suzuki (2023) | MLP sobre parámetros estructurales | Cuatro parámetros estructurales bastan para predecir el desempeño | https://doi.org/10.1016/j.matdes.2023.111969 |
| 8 | Harris (2024) | ML para aletas biomórficas | MAPE <5% y hasta 1,7× más transferencia con menos material | https://doi.org/10.1016/j.tsep.2024.102606 |
| 9 | Elahi (2024) | ML sobre datos CFD (panal) | Nu +171%; R² hasta 0,999 en caída de presión | https://doi.org/10.1016/j.csite.2024.105088 |
| 10 | Lee (2024) | ML multimodal con imágenes | MAPE 1,81% en temperatura máxima con enfoque multimodal | https://doi.org/10.1016/j.csite.2024.104331 |
| 11 | Harris (2024) | ML experimental y manufactura ágil | MAPE <3,5% y mejora térmica del 25–45% | https://doi.org/10.1016/j.ijheatmasstransfer.2024.126581 |
| 12 | Tikadar (2023) | Surrogates ML y algoritmo genético | Mejora termohidráulica del 19–35% con ANN y algoritmo genético | https://doi.org/10.1080/10407790.2023.2266772 |
| 13 | Li (2025) | Red PSO-BP y NSGA-II | PEC hasta 43,66% mayor que la configuración parcialmente llena | https://doi.org/10.1063/5.0278796 |
| 14 | Beltrame (2025) | Surrogate data-driven de condensador | Hasta 15% más ligero; desviación del frente de Pareto 1–2,9% | https://doi.org/10.1016/j.ijheatmasstransfer.2025.127502 |
| 15 | Loka (2023) | GP y MLP en Modelica | GP precisos y eficientes en datos; MLP capturan lo complejo | https://doi.org/10.3384/ecp204599 |
| 16 | Fu (2020) | Comparación de cuatro surrogates | RBF+ANN y Kriging los más precisos; RSM mejor equilibrio coste | https://doi.org/10.1515/phys-2020-0218 |
| 17 | Ma (2026) | CNN y gemelo digital | R²>0,99, error <2% y 7,4% menos resistencia térmica | https://doi.org/10.1016/j.fmre.2026.04.002 |
| 18 | Pai (2023) | ANN para correlaciones de aletas | Correlaciones ANN continuas con ajuste casi exacto a los datos | https://doi.org/10.1080/10407790.2023.2267173 |
| 19 | Curl (2026) | POD combinado con redes neuronales | Speedup de 10^3× a >10^6× con interpretabilidad física | https://doi.org/10.1016/j.aitf.2026.100040 |
| 20 | Xu (2019) | ANN para módulos de potencia | ANN reproduce la respuesta térmica en el dominio del tiempo | https://doi.org/10.1109/iecon.2019.8927494 |
| 21 | Alkin (2025) | Transformers neuronales multi-rama | Entrena en una GPU en un día; predice en segundos | https://doi.org/10.48550/arxiv.2502.09692 |
| 22 | Mao (2025) | Revisión de surrogates ML | Los surrogates ML aceleran mallado, resolución y postprocesado | https://doi.org/10.3390/fluids10080193 |
| 23 | Xie (2024) | TCNN para incendios en túneles | 94% de precisión en 0,034 s por escenario | https://doi.org/10.1016/j.jdd.2024.100002 |
| 24 | Wang (2021) | DeepONet informado por física | Hasta 3 órdenes de magnitud más rápido, sin datos pareados | https://doi.org/10.1126/sciadv.abi8605 |
| 25 | He (2024) | DeepONet sobre nubes de puntos | Entrena en 2 h; predicción >10^5× más rápida que FEM | https://doi.org/10.1016/j.cma.2024.117130 |
