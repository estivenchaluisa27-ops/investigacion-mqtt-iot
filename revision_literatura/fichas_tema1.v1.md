# Tema 1 — Detección de anomalías y ataques en MQTT e IoT con machine learning

25 fichas. Todos los DOIs fueron resueltos en OpenAlex el 2026-12-10. Los campos Objetivo/Metodología/Datos/Conclusión son paráfrasis fieles del resumen (abstract) de cada artículo; cuando el resumen no informa un dato, se indica explícitamente.

## 1. Empowering IoT security: deploying TinyML ensemble techniques for cyberattack detection

- **Autores:** Abderahmane Hamdouchi, Ali Idri
- **Fecha:** 2025
- **Objetivo:** Construir y evaluar técnicas de ensemble TinyML —bagging con Random Forest y boosting con XGBoost, usando árboles de decisión como aprendiz base— para la detección de ciberataques en redes IoT sobre dispositivos con recursos limitados.
- **Metodología:** Se emplearon tres métodos de selección de características (ANOVA, mRMR y chi-cuadrado) con distintos umbrales de características, evaluando 140 ensembles TinyML y 14 variantes de clasificadores individuales en una placa Arduino UNO. Los criterios incluyeron el coeficiente de correlación de Matthew y el kappa de Cohen, junto con tiempo de inferencia (latencia), RAM estática y memoria flash, y el ranking de modelos se realizó mediante el sistema de votación Borda Count.
- **Datos:** NF-ToN-IoT-v2 y NF-BoT-IoT-v2. El resumen no especifica el número de muestras, las clases ni la partición.
- **Conclusión:** La mejor configuración para un IDS basado en TinyML fue XGBoost con 5 estimadores, ANOVA junto con mRMR como selección de características y el 40% de las mejores características, lo que subraya su utilidad para detectar ciberataques en entornos IoT.
- **Revista/Fuente:** Scientific African
- **DOI:** https://doi.org/10.1016/j.sciaf.2025.e02809
- **APA:** Hamdouchi, A., & Idri, A. (2025). Empowering IoT security: deploying TinyML ensemble techniques for cyberattack detection. *Scientific African*. https://doi.org/10.1016/j.sciaf.2025.e02809
- **IEEE:** A. Hamdouchi and A. Idri, "Empowering IoT security: deploying TinyML ensemble techniques for cyberattack detection," *Scientific African*, 2025, doi: 10.1016/j.sciaf.2025.e02809.

## 2. Toward Enhancing Privacy Preservation of a Federated Learning CNN Intrusion Detection System in IoT: Method and Empirical Study

- **Autores:** Damiano Torre, Anitha Chennamaneni, JaeYun Jo, Gitika Vyas, Brandon Sabrsula
- **Fecha:** 2025
- **Objetivo:** Presentar un sistema de detección de intrusiones (IDS) basado en aprendizaje federado que emplea una red neuronal convolucional unidimensional para detectar intrusiones de forma eficiente y precisa en redes IoT, abordando la preservación de la privacidad.
- **Metodología:** Se incorporaron tres técnicas de preservación de privacidad: privacidad diferencial, intercambio de claves Diffie–Hellman y cifrado homomórfico. El enfoque se evaluó en siete datasets públicos de IoT y se comparó con otros IDS recientes entrenados y probados sobre los mismos conjuntos de datos.
- **Datos:** Siete datasets públicos: TON-IoT, IoT-23, BoT-IoT, CIC IoT 2023, CIC IoMT 2024, RT-IoT 2022 y EdgeIIoT. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** El enfoque basado en CNN alcanzó una accuracy, precisión, recall y F1-score promedio de 97.31%, 95.59%, 92.43% y 92.69%, respectivamente, y la aplicación de las tres técnicas de privacidad solo supuso un incremento del 10% en el tiempo de cómputo.
- **Revista/Fuente:** ACM Transactions on Software Engineering and Methodology
- **DOI:** https://doi.org/10.1145/3695998
- **APA:** Torre, D., Chennamaneni, A., Jo, J., Vyas, G., & Sabrsula, B. (2025). Toward Enhancing Privacy Preservation of a Federated Learning CNN Intrusion Detection System in IoT: Method and Empirical Study. *ACM Transactions on Software Engineering and Methodology*. https://doi.org/10.1145/3695998
- **IEEE:** D. Torre, A. Chennamaneni, J. Jo, G. Vyas, and B. Sabrsula, "Toward Enhancing Privacy Preservation of a Federated Learning CNN Intrusion Detection System in IoT: Method and Empirical Study," *ACM Transactions on Software Engineering and Methodology*, 2025, doi: 10.1145/3695998.

## 3. Evaluating Federated Learning for intrusion detection in Internet of Things: Review and challenges

- **Autores:** Enrique Mármol Campos, Pablo Fernández Saura, Aurora González-Vidal, José L. Hernández-Ramos, Jorge Bernal Bernabé, Gianmarco Baldini, Antonio Skármeta
- **Fecha:** 2021
- **Objetivo:** Evaluar un enfoque de IDS habilitado para aprendizaje federado basado en un clasificador multiclase bajo distintas distribuciones de datos para la detección de ataques en un escenario IoT, e identificar retos y direcciones futuras para su despliegue en escenarios reales.
- **Metodología:** Se definieron tres configuraciones obtenidas al particionar el dataset ToN_IoT según la dirección IP de los dispositivos IoT y el tipo de ataque, y se evaluó el impacto de distintas funciones de agregación utilizando el framework IBMFL como implementación de aprendizaje federado.
- **Datos:** ToN_IoT, particionado en tres configuraciones según la dirección IP de los dispositivos y el tipo de ataque. El resumen no especifica el número de muestras.
- **Conclusión:** El trabajo identifica un conjunto de retos y direcciones futuras a partir de la literatura existente y del análisis de los resultados de la evaluación; el resumen no reporta métricas numéricas concretas.
- **Revista/Fuente:** Computer Networks
- **DOI:** https://doi.org/10.1016/j.comnet.2021.108661
- **APA:** Mármol Campos, E., Fernández Saura, P., González-Vidal, A., Hernández-Ramos, J. L., Bernal Bernabé, J., Baldini, G., & Skármeta, A. (2021). Evaluating Federated Learning for intrusion detection in Internet of Things: Review and challenges. *Computer Networks*. https://doi.org/10.1016/j.comnet.2021.108661
- **IEEE:** E. Mármol Campos, P. Fernández Saura, A. González-Vidal, J. L. Hernández-Ramos, J. Bernal Bernabé, G. Baldini, and A. Skármeta, "Evaluating Federated Learning for intrusion detection in Internet of Things: Review and challenges," *Computer Networks*, 2021, doi: 10.1016/j.comnet.2021.108661.

## 4. TNN-IDS: Transformer neural network-based intrusion detection system for MQTT-enabled IoT Networks

- **Autores:** Safi Ullah, Jawad Elsayed Ahmad, Muazzam Ali Khan, Mohammed S. Alshehri, Wadii Boulila, Anis Koubâa, Sana Ullah Jan, Mehwish Iqbal
- **Fecha:** 2023
- **Objetivo:** Introducir un sistema de detección de intrusiones basado en red neuronal Transformer (TNN-IDS) diseñado específicamente para redes IoT habilitadas para MQTT, con el fin de mejorar la detección de actividades maliciosas pese al desbalanceo de los datos de entrenamiento.
- **Metodología:** El TNN-IDS aprovecha la capacidad de procesamiento paralelo de la red neuronal Transformer, lo que acelera el aprendizaje y mejora la detección de ataques. El sistema se comparó con diversos IDS basados en enfoques de machine learning y deep learning.
- **Datos:** No especificado en el resumen.
- **Conclusión:** El TNN-IDS superó a los demás sistemas en la detección de actividad maliciosa y alcanzó una accuracy óptima de 99.9%.
- **Revista/Fuente:** Computer Networks
- **DOI:** https://doi.org/10.1016/j.comnet.2023.110072
- **APA:** Ullah, S., Ahmad, J. E., Khan, M. A., Alshehri, M. S., Boulila, W., Koubâa, A., Jan, S. U., & Iqbal, M. (2023). TNN-IDS: Transformer neural network-based intrusion detection system for MQTT-enabled IoT Networks. *Computer Networks*. https://doi.org/10.1016/j.comnet.2023.110072
- **IEEE:** S. Ullah, J. E. Ahmad, M. A. Khan, M. S. Alshehri, W. Boulila, A. Koubâa, S. U. Jan, and M. Iqbal, "TNN-IDS: Transformer neural network-based intrusion detection system for MQTT-enabled IoT Networks," *Computer Networks*, 2023, doi: 10.1016/j.comnet.2023.110072.

## 5. DoS/DDoS-MQTT-IoT: A dataset for evaluating intrusions in IoT networks using the MQTT protocol

- **Autores:** Alaa Alatram, Leslie F. Sikos, Mike Johnstone, Patryk Szewczyk, James Jin Kang
- **Fecha:** 2023
- **Objetivo:** Presentar el dataset DoS/DDoS-MQTT-IoT, que contiene diversos escenarios de ataque DoS/DDoS con tráfico MQTT, para ayudar a desarrollar y probar contramedidas contra este tipo de ataques.
- **Metodología:** Se construyó un testbed físico de IoT y se generó un gran volumen de datos que incluía tráfico MQTT estándar y 10 escenarios de DoS. La usabilidad del dataset se evaluó mediante machine learning.
- **Datos:** Dataset DoS/DDoS-MQTT-IoT generado en un testbed físico, con tráfico MQTT estándar y 10 escenarios de DoS. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** El dataset permite desarrollar y probar contramedidas contra ataques DoS/DDoS en MQTT; el resumen no reporta métricas de detección numéricas.
- **Revista/Fuente:** Computer Networks
- **DOI:** https://doi.org/10.1016/j.comnet.2023.109809
- **APA:** Alatram, A., Sikos, L. F., Johnstone, M., Szewczyk, P., & Kang, J. J. (2023). DoS/DDoS-MQTT-IoT: A dataset for evaluating intrusions in IoT networks using the MQTT protocol. *Computer Networks*. https://doi.org/10.1016/j.comnet.2023.109809
- **IEEE:** A. Alatram, L. F. Sikos, M. Johnstone, P. Szewczyk, and J. J. Kang, "DoS/DDoS-MQTT-IoT: A dataset for evaluating intrusions in IoT networks using the MQTT protocol," *Computer Networks*, 2023, doi: 10.1016/j.comnet.2023.109809.

## 6. Enhancing MQTT Intrusion Detection in IoT Using Machine Learning and Feature Engineering

- **Autores:** Iwan Handoyo Putro, Tohari Ahmad, Royyana Muslim Ijtihadie
- **Fecha:** 2025
- **Objetivo:** Mejorar el rendimiento de los sistemas de detección de intrusiones en redes basadas en MQTT mediante enfoques de machine learning e ingeniería de características.
- **Metodología:** Se evaluaron siete modelos de machine learning (SGD, regresión logística, Random Forests, árbol de decisión, Naïve Bayes, k-NN y XGBoost) para detectar y clasificar anomalías de tráfico. El framework propuesto genera nuevas características mediante el método de distancia euclidiana.
- **Datos:** No especificado en el resumen.
- **Conclusión:** Tras aplicar el framework, el modelo k-NN alcanzó una accuracy de 98.90% con precisión de 99.11%, recall de 99.66% y F1 de 99.39%; el árbol de decisión redujo el FPR de 63.98% a 11.79% y elevó la especificidad de 39.02% a 97.03%.
- **Revista/Fuente:** IEEE Open Journal of the Communications Society
- **DOI:** https://doi.org/10.1109/ojcoms.2025.3610132
- **APA:** Putro, I. H., Ahmad, T., & Ijtihadie, R. M. (2025). Enhancing MQTT Intrusion Detection in IoT Using Machine Learning and Feature Engineering. *IEEE Open Journal of the Communications Society*. https://doi.org/10.1109/ojcoms.2025.3610132
- **IEEE:** I. H. Putro, T. Ahmad, and R. M. Ijtihadie, "Enhancing MQTT Intrusion Detection in IoT Using Machine Learning and Feature Engineering," *IEEE Open Journal of the Communications Society*, 2025, doi: 10.1109/ojcoms.2025.3610132.

## 7. Intrusion Detection Based on Privacy-Preserving Federated Learning for the Industrial IoT

- **Autores:** Pedro Ruzafa Alcazar, Pablo Fernández Saura, Enrique Mármol Campos, Aurora González-Vidal, José L. Hernández-Ramos, Jorge Bernal Bernabé, Antonio Skármeta
- **Fecha:** 2021
- **Objetivo:** Proporcionar una evaluación exhaustiva de las técnicas de privacidad diferencial aplicadas durante el entrenamiento de un IDS habilitado para aprendizaje federado en el IoT industrial.
- **Metodología:** Se trabajó con datos no independientes e idénticamente distribuidos del dataset ToN_IoT y se comparó la accuracy obtenida bajo distintos requisitos de privacidad y funciones de agregación, concretamente FedAvg y la recién propuesta Fed+.
- **Datos:** ToN_IoT, con distribución de datos no i.i.d. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** Según la evaluación, el uso de Fed+ en esta configuración proporciona resultados similares incluso cuando se incluye ruido en el proceso de entrenamiento federado.
- **Revista/Fuente:** IEEE Transactions on Industrial Informatics
- **DOI:** https://doi.org/10.1109/tii.2021.3126728
- **APA:** Ruzafa Alcazar, P., Fernández Saura, P., Mármol Campos, E., González-Vidal, A., Hernández-Ramos, J. L., Bernal Bernabé, J., & Skármeta, A. (2021). Intrusion Detection Based on Privacy-Preserving Federated Learning for the Industrial IoT. *IEEE Transactions on Industrial Informatics*. https://doi.org/10.1109/tii.2021.3126728
- **IEEE:** P. Ruzafa Alcazar, P. Fernández Saura, E. Mármol Campos, A. González-Vidal, J. L. Hernández-Ramos, J. Bernal Bernabé, and A. Skármeta, "Intrusion Detection Based on Privacy-Preserving Federated Learning for the Industrial IoT," *IEEE Transactions on Industrial Informatics*, 2021, doi: 10.1109/tii.2021.3126728.

## 8. Federated Deep Learning for Zero-Day Botnet Attack Detection in IoT-Edge Devices

- **Autores:** Segun Isaiah Popoola, Ruth Ande, Bamidele Adebisi, Guan Gui, Mohammad Ali A. Hammoudeh, Olamide Jogunola
- **Fecha:** 2021
- **Objetivo:** Proponer un método de deep learning federado (FDL) para la detección de ataques botnet de día cero que evite la fuga de privacidad de los datos en dispositivos IoT-edge.
- **Metodología:** Se emplea una arquitectura de red neuronal profunda (DNN) óptima para la clasificación de tráfico de red; un servidor de parámetros coordina el entrenamiento independiente de los modelos DNN en múltiples dispositivos IoT-edge y el algoritmo de promediado federado (FedAvg) agrega las actualizaciones locales, generando un modelo global tras varias rondas de comunicación.
- **Datos:** Bot-IoT y N-BaIoT, con escenarios simulados de ataques botnet de día cero en dispositivos IoT-edge. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** El modelo FDL detectó ataques botnet de día cero con alto rendimiento de clasificación, garantizó privacidad y seguridad, y presentó baja sobrecarga de comunicación, bajo uso de memoria para almacenar datos de entrenamiento y baja latencia, superando a los métodos CDL, DL localizado y DL distribuido.
- **Revista/Fuente:** IEEE Internet of Things Journal
- **DOI:** https://doi.org/10.1109/jiot.2021.3100755
- **APA:** Popoola, S. I., Ande, R., Adebisi, B., Gui, G., Hammoudeh, M. A. A., & Jogunola, O. (2021). Federated Deep Learning for Zero-Day Botnet Attack Detection in IoT-Edge Devices. *IEEE Internet of Things Journal*. https://doi.org/10.1109/jiot.2021.3100755
- **IEEE:** S. I. Popoola, R. Ande, B. Adebisi, G. Gui, M. A. A. Hammoudeh, and O. Jogunola, "Federated Deep Learning for Zero-Day Botnet Attack Detection in IoT-Edge Devices," *IEEE Internet of Things Journal*, 2021, doi: 10.1109/jiot.2021.3100755.

## 9. Towards an Explainable Universal Feature Set for IoT Intrusion Detection

- **Autores:** Mohammed M. Alani, Ali Miri
- **Fecha:** 2022
- **Objetivo:** Presentar un método explicable y eficiente para seleccionar las características universales más efectivas de los datasets de detección de intrusiones en IoT, que ayude a producir sistemas de detección altamente precisos y eficientes.
- **Metodología:** El método se aplicó a tres datasets y dio como resultado la selección de seis características universales de flujo de red. Se utilizó Shapley additive explanation para explicar las características seleccionadas y comprobar la alineación de la explicación con las técnicas de ataque actuales.
- **Datos:** TON_IoT, Aposemat IoT-23 e IoT-ID. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** El método produjo una accuracy de 99.62% con un tiempo de predicción reducido hasta en 70%.
- **Revista/Fuente:** Sensors
- **DOI:** https://doi.org/10.3390/s22155690
- **APA:** Alani, M. M., & Miri, A. (2022). Towards an Explainable Universal Feature Set for IoT Intrusion Detection. *Sensors*. https://doi.org/10.3390/s22155690
- **IEEE:** M. M. Alani and A. Miri, "Towards an Explainable Universal Feature Set for IoT Intrusion Detection," *Sensors*, 2022, doi: 10.3390/s22155690.

## 10. Trustworthy Adaptive AI for Real-Time Intrusion Detection in Industrial IoT Security

- **Autores:** Mohammad Al Rawajbeh, M. Amala Jayanthi, Lakshmana Kumar Ramasamy, Firoz Khan
- **Fecha:** 2025
- **Objetivo:** Presentar un sistema de detección de intrusiones ligero y adaptativo basado en IA para entornos de IoT industrial que detecte ciberamenazas en tiempo real y explique sus predicciones a los operadores humanos.
- **Metodología:** El sistema combina un ensemble de modelos de aprendizaje en línea que se adaptan al comportamiento cambiante de la red con SHAP para explicar las predicciones. Se validó con los datasets ToN_IoT y Bot-IoT y se probó en un testbed IIoT basado en Raspberry Pi 5.
- **Datos:** ToN_IoT y Bot-IoT. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** El sistema detecta amenazas con 96.4% de accuracy, produce 2.1% de falsos positivos y requiere 35 ms en promedio para la detección en dispositivos edge con recursos limitados.
- **Revista/Fuente:** IoT
- **DOI:** https://doi.org/10.3390/iot6030053
- **APA:** Al Rawajbeh, M., Jayanthi, M. A., Ramasamy, L. K., & Khan, F. (2025). Trustworthy Adaptive AI for Real-Time Intrusion Detection in Industrial IoT Security. *IoT*. https://doi.org/10.3390/iot6030053
- **IEEE:** M. Al Rawajbeh, M. A. Jayanthi, L. K. Ramasamy, and F. Khan, "Trustworthy Adaptive AI for Real-Time Intrusion Detection in Industrial IoT Security," *IoT*, 2025, doi: 10.3390/iot6030053.

## 11. An optimal federated learning-based intrusion detection for IoT environment

- **Autores:** A. Karunamurthy, K. Vijayan, Pravin R. Kshirsagar, Kuan Tak Tan
- **Fecha:** 2025
- **Objetivo:** Presentar un enfoque de detección de intrusiones basado en aprendizaje federado que entrena clasificadores de deep learning en redes IoT y detecta distintos tipos de ataques.
- **Metodología:** Se emplea el algoritmo de optimización Chimp para seleccionar las características óptimas, y el enfoque se validó mediante experimentación con el dataset benchmark MQTT.
- **Datos:** Dataset benchmark MQTT. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** El IDS basado en aprendizaje federado propuesto alcanzó una accuracy máxima de detección de 95.59%, superior a la de los algoritmos de machine learning tradicionales.
- **Revista/Fuente:** Scientific Reports
- **DOI:** https://doi.org/10.1038/s41598-025-93501-8
- **APA:** Karunamurthy, A., Vijayan, K., Kshirsagar, P. R., & Tan, K. T. (2025). An optimal federated learning-based intrusion detection for IoT environment. *Scientific Reports*. https://doi.org/10.1038/s41598-025-93501-8
- **IEEE:** A. Karunamurthy, K. Vijayan, P. R. Kshirsagar, and K. T. Tan, "An optimal federated learning-based intrusion detection for IoT environment," *Scientific Reports*, 2025, doi: 10.1038/s41598-025-93501-8.

## 12. Graph-based federated learning approach for intrusion detection in IoT networks

- **Autores:** Fouad Al Tfaily, Zakariya Ghalmane, Mohamed-el-Amine Brahmia, Hussein Hazimeh, Ali H. Jaber, Mourad Zghal
- **Fecha:** 2025
- **Objetivo:** Proponer FedGATSage, una arquitectura de aprendizaje federado que integra Graph Attention Networks en el cliente con GraphSAGE en el servidor mediante abstracción de comunidades, para detectar ataques coordinados en redes IoT.
- **Metodología:** La arquitectura emplea variantes especializadas de detector para distintos tipos de ataque y embeddings basados en comunidades que agregan la información de grupos de nodos en el cliente antes de enviarla al servidor. Se realizaron experimentos sobre NF-ToN-IoT y CIC-ToN-IoT.
- **Datos:** NF-ToN-IoT y CIC-ToN-IoT. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** FedGATSage logra un rendimiento comparable a los enfoques centralizados conservando la privacidad, supera significativamente a las soluciones federadas existentes, detecta ataques coordinados que los métodos actuales no pueden manejar y reduce la sobrecarga de comunicación en 85%.
- **Revista/Fuente:** Scientific Reports
- **DOI:** https://doi.org/10.1038/s41598-025-25175-1
- **APA:** Al Tfaily, F., Ghalmane, Z., Brahmia, M.-E.-A., Hazimeh, H., Jaber, A. H., & Zghal, M. (2025). Graph-based federated learning approach for intrusion detection in IoT networks. *Scientific Reports*. https://doi.org/10.1038/s41598-025-25175-1
- **IEEE:** F. Al Tfaily, Z. Ghalmane, M.-E.-A. Brahmia, H. Hazimeh, A. H. Jaber, and M. Zghal, "Graph-based federated learning approach for intrusion detection in IoT networks," *Scientific Reports*, 2025, doi: 10.1038/s41598-025-25175-1.

## 13. FedPrIDS: Privacy-Preserving Federated Learning for Collaborative Network Intrusion Detection in IoT

- **Autores:** Sameer Mankotia, Daniel Conte de Leon, Bhaskar Prasad Rimal
- **Fecha:** 2026
- **Objetivo:** Describir el diseño, la implementación y la evaluación de FedPrIDS, un sistema de aprendizaje federado que preserva la privacidad para la detección colaborativa de intrusiones de red en IoT.
- **Metodología:** Se realizó una evaluación experimental con tres datasets públicos de intrusiones de red; a partir de las etiquetas de tipo de ataque se crearon cinco organizaciones ficticias (Financial, Technology, Healthcare, Government y University) y se evaluó la accuracy del IDS antes y después del intercambio de inteligencia.
- **Datos:** CIC-IDS-2017, UNSW-NB15 y Bot-IoT. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** FedPrIDS mostró una ganancia neta de accuracy de detección de 8.5% a 14.4% frente a un enfoque no federado, una accuracy federada de 90.3% en CIC-IDS-2017, 89.7% en UNSW-NB15 y 92.1% en Bot-IoT, mantuvo la privacidad de los datos compartidos, redujo la sobrecarga de comunicación interorganizacional en un promedio de 50% y convergió en 20 rondas de entrenamiento.
- **Revista/Fuente:** Journal of Cybersecurity and Privacy
- **DOI:** https://doi.org/10.3390/jcp6010010
- **APA:** Mankotia, S., Conte de Leon, D., & Rimal, B. P. (2026). FedPrIDS: Privacy-Preserving Federated Learning for Collaborative Network Intrusion Detection in IoT. *Journal of Cybersecurity and Privacy*. https://doi.org/10.3390/jcp6010010
- **IEEE:** S. Mankotia, D. Conte de Leon, and B. P. Rimal, "FedPrIDS: Privacy-Preserving Federated Learning for Collaborative Network Intrusion Detection in IoT," *Journal of Cybersecurity and Privacy*, 2026, doi: 10.3390/jcp6010010.

## 14. An optimized stacking-based TinyML model for attack detection in IoT networks

- **Autores:** Anshika Sharma, Shalli Rani, Mohammad Shabaz
- **Fecha:** 2025
- **Objetivo:** Proponer un modelo TinyML basado en stacking para la detección de ataques en redes IoT, que detecte de forma eficiente y sin sobrecarga computacional adicional.
- **Metodología:** Se aplicó un ensemble de stacking que combina modelos ligeros de árbol de decisión (DT) y una pequeña red neuronal (NN), con preprocesamiento de codificación de etiquetas, selección de características y estandarización de datos. El rendimiento se evaluó con accuracy, precisión, recall, F1-score, especificidad y tasa de falsos positivos (FPR).
- **Datos:** ToN-IoT, con un total de 461,008 instancias etiquetadas y 10 tipos de categorías de ataque. La partición no se especifica en el resumen.
- **Conclusión:** El modelo TinyML apilado superó a los métodos de machine learning tradicionales en eficiencia y rendimiento de detección, con una accuracy de 99.98%, una latencia de inferencia promedio de 0.12 ms y un consumo de energía estimado de 0.01 mW.
- **Revista/Fuente:** PLoS ONE
- **DOI:** https://doi.org/10.1371/journal.pone.0329227
- **APA:** Sharma, A., Rani, S., & Shabaz, M. (2025). An optimized stacking-based TinyML model for attack detection in IoT networks. *PLoS ONE*. https://doi.org/10.1371/journal.pone.0329227
- **IEEE:** A. Sharma, S. Rani, and M. Shabaz, "An optimized stacking-based TinyML model for attack detection in IoT networks," *PLoS ONE*, 2025, doi: 10.1371/journal.pone.0329227.

## 15. Lightweight Machine Learning Models for Intrusion Detection on IoT Devices

- **Autores:** Jonathan Lundqvist, Anel Hadzic, Torstein Mo Kirkeluten, Håkon Pedersen, Jacob Holth, Magnus H. Johansson, Moritz P. N. Halkjelsvik
- **Fecha:** 2025
- **Objetivo:** Evaluar la viabilidad de modelos de machine learning ligeros y eficientes para la detección de intrusiones multiclase en dispositivos IoT con limitaciones estrictas de CPU, RAM y memoria.
- **Metodología:** Se compararon un árbol de decisión (DT), Light Gradient Boosting Machine (LightGBM), una red neuronal feedforward (FNN) y una FNN optimizada para TinyML.
- **Datos:** ToN_IoT. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** La FNN optimizada para TinyML ofreció el mejor equilibrio entre accuracy y capacidad de despliegue, con un F1-score de 0.976, un throughput de inferencia de ≈120,000 paquetes por segundo y un tamaño de modelo de solo 31 KB.
- **Revista/Fuente:** Norsk IKT-konferanse for forskning og utdanning
- **DOI:** https://doi.org/10.5324/jrxdjb92
- **APA:** Lundqvist, J., Hadzic, A., Kirkeluten, T. M., Pedersen, H., Holth, J., Johansson, M. H., & Halkjelsvik, M. P. N. (2025). Lightweight Machine Learning Models for Intrusion Detection on IoT Devices. *Norsk IKT-konferanse for forskning og utdanning*. https://doi.org/10.5324/jrxdjb92
- **IEEE:** J. Lundqvist, A. Hadzic, T. M. Kirkeluten, H. Pedersen, J. Holth, M. H. Johansson, and M. P. N. Halkjelsvik, "Lightweight Machine Learning Models for Intrusion Detection on IoT Devices," *Norsk IKT-konferanse for forskning og utdanning*, 2025, doi: 10.5324/jrxdjb92.

## 16. Towards Privacy-Preserving Deep Learning for Intelligent IoT Botnet Detection

- **Autores:** Ariwan M. Rasool, Nader Sohrabi Safa, Consolée Mbarushimana
- **Fecha:** 2026
- **Objetivo:** Comparar empíricamente tres enfoques de modelado para la detección de botnets en IoT en configuraciones binaria y multiclase, manteniendo una alta accuracy y protegiendo la privacidad.
- **Metodología:** Se compararon machine learning con características artesanales y Random Forest (RF), deep learning centralizado (CDL) con DNN/LSTM/BiLSTM y deep learning federado (FDL) con las mismas arquitecturas. Los hiperparámetros se seleccionaron mediante búsqueda aleatoria sobre subconjuntos estratificados y luego se fijaron para el entrenamiento final.
- **Datos:** Bot-IoT y N-BaIoT, en escenarios binario y multiclase. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** En detección binaria todos los enfoques alcanzaron un rendimiento casi perfecto (CDL-DNN con accuracy perfecta en Bot-IoT y RF con solo cuatro falsos positivos de benigno a ataque), y el entrenamiento federado conservó la mayor parte de la accuracy centralizada evitando la centralización de datos crudos.
- **Revista/Fuente:** Applied Sciences
- **DOI:** https://doi.org/10.3390/app16031665
- **APA:** Rasool, A. M., Sohrabi Safa, N., & Mbarushimana, C. (2026). Towards Privacy-Preserving Deep Learning for Intelligent IoT Botnet Detection. *Applied Sciences*. https://doi.org/10.3390/app16031665
- **IEEE:** A. M. Rasool, N. Sohrabi Safa, and C. Mbarushimana, "Towards Privacy-Preserving Deep Learning for Intelligent IoT Botnet Detection," *Applied Sciences*, 2026, doi: 10.3390/app16031665.

## 17. Design and Development of a Deep Learning-Based Model for Anomaly Detection in IoT Networks

- **Autores:** Imtiaz Ullah, Qusay H. Mahmoud
- **Fecha:** 2021
- **Objetivo:** Diseñar y desarrollar un modelo novedoso de detección de anomalías basado en deep learning para redes IoT.
- **Metodología:** Se creó un modelo de clasificación multiclase con redes neuronales convolucionales implementadas en 1D, 2D y 3D, y se utilizó transfer learning sobre el modelo multiclase preentrenado para la clasificación binaria y multiclase.
- **Datos:** BoT-IoT, IoT Network Intrusion, MQTT-IoT-IDS2020 e IoT-23. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** Los modelos de clasificación binaria y multiclase alcanzaron una alta accuracy, precisión, recall y F1-score en comparación con implementaciones de deep learning existentes; el resumen no reporta cifras concretas.
- **Revista/Fuente:** IEEE Access
- **DOI:** https://doi.org/10.1109/access.2021.3094024
- **APA:** Ullah, I., & Mahmoud, Q. H. (2021). Design and Development of a Deep Learning-Based Model for Anomaly Detection in IoT Networks. *IEEE Access*. https://doi.org/10.1109/access.2021.3094024
- **IEEE:** I. Ullah and Q. H. Mahmoud, "Design and Development of a Deep Learning-Based Model for Anomaly Detection in IoT Networks," *IEEE Access*, 2021, doi: 10.1109/access.2021.3094024.

## 18. Design and Development of RNN Anomaly Detection Model for IoT Networks

- **Autores:** Imtiaz Ullah, Qusay H. Mahmoud
- **Fecha:** 2022
- **Objetivo:** Proponer un modelo novedoso de deep learning para detectar anomalías en redes IoT mediante redes neuronales recurrentes.
- **Metodología:** El modelo se implementó con enfoques basados en LSTM, BiLSTM y GRU, y se propuso además un modelo híbrido basado en redes convolucionales y recurrentes, así como un modelo ligero de deep learning para clasificación binaria con LSTM, BiLSTM y GRU.
- **Datos:** NSLKDD, BoT-IoT, IoT-NI, MQTT, MQTTset, IoT-23 e IoT-DS2. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** Los modelos de clasificación binaria y multiclase propuestos alcanzaron una alta accuracy, precisión, recall y F1-score frente a las implementaciones de deep learning actuales; el resumen no reporta cifras concretas.
- **Revista/Fuente:** IEEE Access
- **DOI:** https://doi.org/10.1109/access.2022.3176317
- **APA:** Ullah, I., & Mahmoud, Q. H. (2022). Design and Development of RNN Anomaly Detection Model for IoT Networks. *IEEE Access*. https://doi.org/10.1109/access.2022.3176317
- **IEEE:** I. Ullah and Q. H. Mahmoud, "Design and Development of RNN Anomaly Detection Model for IoT Networks," *IEEE Access*, 2022, doi: 10.1109/access.2022.3176317.

## 19. An explainable deep learning-enabled intrusion detection framework in IoT networks

- **Autores:** Marwa Keshk, Nickolaos Koroniotis, Nam Pham, Nour Moustafa, Benjamin Turnbull, Albert Y. Zomaya
- **Fecha:** 2023
- **Objetivo:** Proponer un marco novedoso de detección de intrusiones explicable en redes IoT que identifique ciberataques y explique las decisiones del modelo.
- **Metodología:** Se desarrolló un IDS con un modelo LSTM para identificar ciberataques, entrenado y evaluado sobre un conjunto novedoso de características de entrada extraídas mediante el marco SPIP (Shapley Additive exPlanations, Permutation Feature Importance, Individual Conditional Expectation y Partial Dependence Plot).
- **Datos:** NSL-KDD, UNSW-NB15 y TON_IoT. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** El marco SPIP logró una alta accuracy de detección, tiempo de procesamiento e interpretabilidad de las características y salidas del modelo en comparación con otras técnicas; el resumen no reporta cifras concretas.
- **Revista/Fuente:** Information Sciences
- **DOI:** https://doi.org/10.1016/j.ins.2023.119000
- **APA:** Keshk, M., Koroniotis, N., Pham, N., Moustafa, N., Turnbull, B., & Zomaya, A. Y. (2023). An explainable deep learning-enabled intrusion detection framework in IoT networks. *Information Sciences*. https://doi.org/10.1016/j.ins.2023.119000
- **IEEE:** M. Keshk, N. Koroniotis, N. Pham, N. Moustafa, B. Turnbull, and A. Y. Zomaya, "An explainable deep learning-enabled intrusion detection framework in IoT networks," *Information Sciences*, 2023, doi: 10.1016/j.ins.2023.119000.

## 20. A stacking ensemble of deep learning models for IoT intrusion detection

- **Autores:** Riccardo Lazzarini, Huaglory Tianfield, Vassilis Charissis
- **Fecha:** 2023
- **Objetivo:** Proponer un enfoque novedoso de detección de intrusiones en IoT basado en un ensemble de stacking de modelos de deep learning denominado DIS-IoT (Deep Integrated Stacking for the IoT).
- **Metodología:** DIS-IoT combina cuatro modelos de deep learning diferentes en una capa DL totalmente conectada, creando un modelo ensemble autónomo. Se evaluó en clasificación binaria y multiclase y se comparó con otros métodos estándar de deep learning.
- **Datos:** ToN_IoT, CICIDS2017 y SWaT. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** DIS-IoT alcanza una alta accuracy con una tasa muy baja de falsos positivos (FPR) en todos los datasets, es comparable a otros trabajos en clasificación binaria y los supera en clasificación multiclase sobre ToN_IoT.
- **Revista/Fuente:** Knowledge-Based Systems
- **DOI:** https://doi.org/10.1016/j.knosys.2023.110941
- **APA:** Lazzarini, R., Tianfield, H., & Charissis, V. (2023). A stacking ensemble of deep learning models for IoT intrusion detection. *Knowledge-Based Systems*. https://doi.org/10.1016/j.knosys.2023.110941
- **IEEE:** R. Lazzarini, H. Tianfield, and V. Charissis, "A stacking ensemble of deep learning models for IoT intrusion detection," *Knowledge-Based Systems*, 2023, doi: 10.1016/j.knosys.2023.110941.

## 21. Secure-MQTT: an efficient fuzzy logic-based approach to detect DoS attack in MQTT protocol for internet of things

- **Autores:** A. Haripriya, Kulothungan Kanagasabai
- **Fecha:** 2019
- **Objetivo:** Proponer Secure-MQTT, un esquema ligero de detección de intrusiones basado en lógica difusa, para detectar la actividad maliciosa de los nodos (ataques DoS) durante la comunicación entre dispositivos IoT.
- **Metodología:** El sistema difuso detecta el comportamiento malicioso del nodo mediante un mecanismo de interpolación de reglas difusas que genera reglas dinámicamente, evitando el uso de una base de reglas densa. Los resultados de simulación se compararon con los de métodos existentes.
- **Datos:** No especificado en el resumen.
- **Conclusión:** Los resultados de simulación muestran que el método propuesto detecta los ataques con mayor precisión que los métodos existentes; el resumen no reporta cifras numéricas.
- **Revista/Fuente:** EURASIP Journal on Wireless Communications and Networking
- **DOI:** https://doi.org/10.1186/s13638-019-1402-8
- **APA:** Haripriya, A., & Kanagasabai, K. (2019). Secure-MQTT: an efficient fuzzy logic-based approach to detect DoS attack in MQTT protocol for internet of things. *EURASIP Journal on Wireless Communications and Networking*. https://doi.org/10.1186/s13638-019-1402-8
- **IEEE:** A. Haripriya and K. Kanagasabai, "Secure-MQTT: an efficient fuzzy logic-based approach to detect DoS attack in MQTT protocol for internet of things," *EURASIP Journal on Wireless Communications and Networking*, 2019, doi: 10.1186/s13638-019-1402-8.

## 22. Denial of service attack detection through machine learning for the IoT

- **Autores:** Naeem Syed, Zubair Ahmed Baig, Ahmed Ibrahim, Craig Valli
- **Fecha:** 2020
- **Objetivo:** Proponer un marco de detección de ataques DoS en la capa de aplicación para el protocolo MQTT y probarlo con escenarios legítimos y de ataque conformes al protocolo.
- **Metodología:** Se desarrolló un marco de detección basado en machine learning para proteger los brokers MQTT, y mediante experimentos se demostró el impacto de estos ataques en distintos brokers y se evaluó la eficacia del marco propuesto.
- **Datos:** No especificado en el resumen.
- **Conclusión:** Los atacantes pueden saturar los recursos del servidor incluso cuando el acceso legítimo fue denegado a los brokers MQTT y los recursos estaban restringidos; las características de tamaño de campo y longitud redujeron drásticamente las tasas de falsos positivos y son adecuadas para detectar ataques en IoT.
- **Revista/Fuente:** Journal of Information and Telecommunication
- **DOI:** https://doi.org/10.1080/24751839.2020.1767484
- **APA:** Syed, N., Baig, Z. A., Ibrahim, A., & Valli, C. (2020). Denial of service attack detection through machine learning for the IoT. *Journal of Information and Telecommunication*. https://doi.org/10.1080/24751839.2020.1767484
- **IEEE:** N. Syed, Z. A. Baig, A. Ibrahim, and C. Valli, "Denial of service attack detection through machine learning for the IoT," *Journal of Information and Telecommunication*, 2020, doi: 10.1080/24751839.2020.1767484.

## 23. Securing constrained IoT systems: A lightweight machine learning approach for anomaly detection and prevention

- **Autores:** Zainab Alwaisi, Tanesh Kumar, Erkki Harjula, Simone Soderi
- **Fecha:** 2024
- **Objetivo:** Proponer un mecanismo de detección basado en machine learning para categorizar y detectar ataques en dispositivos IoT con recursos restringidos, considerando a los dispositivos como parte del continuo edge-cloud.
- **Metodología:** Se realizó un análisis comparativo de modelos de machine learning centrado en el consumo de energía y el uso de memoria, comparando estrategias de entrenamiento y detección en la nube, en el edge y en el propio dispositivo, con TinyML en dispositivos pequeños.
- **Datos:** No especificado en el resumen.
- **Conclusión:** El algoritmo de árbol de decisión desplegado en dispositivos inteligentes superó a los demás enfoques en eficiencia de entrenamiento, uso de recursos y detección de ataques con recursos restringidos, con una accuracy superior al 96.9% en todos los modelos presentados.
- **Revista/Fuente:** Internet of Things
- **DOI:** https://doi.org/10.1016/j.iot.2024.101398
- **APA:** Alwaisi, Z., Kumar, T., Harjula, E., & Soderi, S. (2024). Securing constrained IoT systems: A lightweight machine learning approach for anomaly detection and prevention. *Internet of Things*. https://doi.org/10.1016/j.iot.2024.101398
- **IEEE:** Z. Alwaisi, T. Kumar, E. Harjula, and S. Soderi, "Securing constrained IoT systems: A lightweight machine learning approach for anomaly detection and prevention," *Internet of Things*, 2024, doi: 10.1016/j.iot.2024.101398.

## 24. DLST-MQTT: Dynamic and lightweight security over topics MQTT

- **Autores:** Floriano De Rango, Mattia Giovanni Spina, Antonio Iera
- **Fecha:** 2024
- **Objetivo:** Mejorar la arquitectura publish/subscribe de IoT y el protocolo MQTT con mecanismos de seguridad adicionales, escalables y dinámicos, que proporcionen seguridad extremo a extremo reduciendo la sobrecarga y la carga de tráfico en el broker.
- **Metodología:** Se extiende el concepto de "capas de seguridad" entre las que los dispositivos con temas priorizados pueden cambiar, y cada tema tiene características de seguridad que los clientes negocian entre sí. El mecanismo DLST-MQTT se comparó con MQTT estándar y TLS-MQTT en ancho de banda consumido, uso de CPU y RAM, y se definieron niveles de seguridad y dos procedimientos de actualización evaluados.
- **Datos:** No especificado en el resumen.
- **Conclusión:** La seguridad ligera basada en ECC reduce la sobrecarga para dispositivos IoT restringidos y la gestión de seguridad extremo a extremo mejora la escalabilidad; los niveles de seguridad vinculados a los temas permiten un compromiso entre seguridad y recursos, adaptándose a riesgos cambiantes. El resumen no reporta cifras numéricas.
- **Revista/Fuente:** Future Generation Computer Systems
- **DOI:** https://doi.org/10.1016/j.future.2024.107625
- **APA:** De Rango, F., Spina, M. G., & Iera, A. (2024). DLST-MQTT: Dynamic and lightweight security over topics MQTT. *Future Generation Computer Systems*. https://doi.org/10.1016/j.future.2024.107625
- **IEEE:** F. De Rango, M. G. Spina, and A. Iera, "DLST-MQTT: Dynamic and lightweight security over topics MQTT," *Future Generation Computer Systems*, 2024, doi: 10.1016/j.future.2024.107625.

## 25. An Enhanced Hybrid Deep Learning Model for Anomaly Detection in IoT Healthcare Systems

- **Autores:** Praveen Prakash, Priyanka Rathee, Lalit Kumar Awasthi
- **Fecha:** 2026
- **Objetivo:** Proponer un marco híbrido de deep learning que combina BiLSTM y codificadores Transformer con mecanismos de atención por canales para la detección de anomalías en un IoT sanitario.
- **Metodología:** Los mecanismos de atención mejoran el aprendizaje temporal y contextual y ayudan a detectar las clases de ataque minoritarias; para la explicabilidad se utilizaron Integrated Gradients, que identificaron factores temporales y a nivel de características que influyen en el modelo.
- **Datos:** CIC IoMT 2024 WiFi MQTT. El resumen no especifica el número de muestras ni la partición.
- **Conclusión:** El modelo alcanzó 99.66% de accuracy, 99.63 de precisión, 99.65% de F1-score y 99.66% de recall.
- **Revista/Fuente:** IETE Journal of Research
- **DOI:** https://doi.org/10.1080/03772063.2026.2658696
- **APA:** Prakash, P., Rathee, P., & Awasthi, L. K. (2026). An Enhanced Hybrid Deep Learning Model for Anomaly Detection in IoT Healthcare Systems. *IETE Journal of Research*. https://doi.org/10.1080/03772063.2026.2658696
- **IEEE:** P. Prakash, P. Rathee, and L. K. Awasthi, "An Enhanced Hybrid Deep Learning Model for Anomaly Detection in IoT Healthcare Systems," *IETE Journal of Research*, 2026, doi: 10.1080/03772063.2026.2658696.

## Tabla resumen

| # | Autor principal (año) | Enfoque (3–5 palabras) | Hallazgo clave (máx. 12 palabras) | DOI |
|---|---|---|---|---|
| 1 | Hamdouchi (2025) | TinyML ensemble, selección de características | XGBoost con 5 estimadores y 40% de características resulta óptimo | 10.1016/j.sciaf.2025.e02809 |
| 2 | Torre (2025) | FL CNN con privacidad | Accuracy promedio 97.31% con solo 10% de sobrecarga | 10.1145/3695998 |
| 3 | Mármol Campos (2021) | FL para IDS IoT | Tres configuraciones de partición y retos de despliegue identificados | 10.1016/j.comnet.2021.108661 |
| 4 | Ullah (2023) | Transformer para MQTT | TNN-IDS alcanza 99.9% de accuracy | 10.1016/j.comnet.2023.110072 |
| 5 | Alatram (2023) | Dataset DoS/DDoS MQTT | Dataset con tráfico MQTT estándar y 10 escenarios DoS | 10.1016/j.comnet.2023.109809 |
| 6 | Putro (2025) | ML e ingeniería de características | k-NN logra 98.90% de accuracy tras ingeniería de características | 10.1109/ojcoms.2025.3610132 |
| 7 | Ruzafa Alcazar (2021) | Privacidad diferencial en FL | Fed+ mantiene resultados similares incluso con ruido | 10.1109/tii.2021.3126728 |
| 8 | Popoola (2021) | FL para botnet día cero | FDL detecta botnets de día cero superando enfoques centralizados | 10.1109/jiot.2021.3100755 |
| 9 | Alani (2022) | Características universales explicables | Seis características universales, 99.62% de accuracy y 70% menos tiempo | 10.3390/s22155690 |
| 10 | Al Rawajbeh (2025) | IA adaptativa explicable en IIoT | 96.4% de accuracy, 2.1% de falsos positivos y 35 ms | 10.3390/iot6030053 |
| 11 | Karunamurthy (2025) | FL con optimización Chimp | 95.59% de accuracy superando ML tradicional | 10.1038/s41598-025-93501-8 |
| 12 | Al Tfaily (2025) | FL con grafos (GAT y GraphSAGE) | Reduce comunicación 85% y detecta ataques coordinados | 10.1038/s41598-025-25175-1 |
| 13 | Mankotia (2026) | FL colaborativo con privacidad | Ganancia de 8.5–14.4% y convergencia en 20 rondas | 10.3390/jcp6010010 |
| 14 | Sharma (2025) | Stacking TinyML | 99.98% de accuracy con 0.12 ms de latencia | 10.1371/journal.pone.0329227 |
| 15 | Lundqvist (2025) | Modelos ligeros on-device | FNN TinyML con F1 0.976, 31 KB y 120,000 pps | 10.5324/jrxdjb92 |
| 16 | Rasool (2026) | Comparativa RF, CDL y FDL | RF competitivo y FL conserva casi toda la accuracy centralizada | 10.3390/app16031665 |
| 17 | Ullah (2021) | CNN 1D/2D/3D con transferencia | CNN 1D/2D/3D supera implementaciones previas de deep learning | 10.1109/access.2021.3094024 |
| 18 | Ullah (2022) | RNN híbridas LSTM, BiLSTM y GRU | Modelos RNN e híbridos superan implementaciones actuales de deep learning | 10.1109/access.2022.3176317 |
| 19 | Keshk (2023) | XAI con marco SPIP | SPIP aporta alta accuracy de detección e interpretabilidad | 10.1016/j.ins.2023.119000 |
| 20 | Lazzarini (2023) | Stacking profundo DIS-IoT | DIS-IoT supera al estado del arte en clasificación multiclase | 10.1016/j.knosys.2023.110941 |
| 21 | Haripriya (2019) | Lógica difusa Secure-MQTT | Detecta DoS con mayor precisión que métodos existentes | 10.1186/s13638-019-1402-8 |
| 22 | Syed (2020) | ML para DoS en MQTT | Características de tamaño y longitud reducen falsos positivos | 10.1080/24751839.2020.1767484 |
| 23 | Alwaisi (2024) | TinyML vs edge vs cloud | Árbol de decisión en dispositivo supera alternativas, accuracy >96.9% | 10.1016/j.iot.2024.101398 |
| 24 | De Rango (2024) | Capas de seguridad MQTT | Seguridad ECC ligera reduce sobrecarga en dispositivos restringidos | 10.1016/j.future.2024.107625 |
| 25 | Prakash (2026) | BiLSTM-Transformer con atención | 99.66% de accuracy en CIC IoMT 2024 WiFi MQTT | 10.1080/03772063.2026.2658696 |
