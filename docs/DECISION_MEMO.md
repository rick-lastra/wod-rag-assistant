# Documento de decisión — `wod-rag-assistant`

**Audiencia:** Directivos de gimnasio / box de CrossFit, producto y clientes no técnicos.
**Fecha:** 2027-01-02

---

## 1. Problema de negocio

Los atletas y entrenadores suelen consultar información dispersa sobre técnica, metodología y acondicionamiento en español e inglés. Un asistente genérico sin control puede **inventar respuestas**, dar **recomendaciones médicas inseguras** o **responder fuera de tema**.

`wod-rag-assistant` resuelve esto con tres garantías:
1. **Responde solo con fuentes verificadas** e incluye citas exactas al artículo/sección.
2. **Se niega a responder** cuando no hay evidencia suficiente en su base documental.
3. **Bloquea intentos de manipulación** (*prompt injection*) y solicitudes de dosis o prescripción médica.

---

## 2. Qué opción recomendamos y por qué

### Motor de búsqueda (encontrar la fuente correcta)

Comparamos tres formas de buscar dentro de **21 documentos bilingües (621 fragmentos)**:

| Opción | ¿Encuentra la fuente en el Top-5? | Precisión en el 1.er resultado (MRR) | Tiempo de respuesta (P95) | Recomendación |
|---|---:|---:|---:|---|
| Solo búsqueda por significado (`vector`) | 100% | 97.2% | 0.04 s | Buena base |
| **Híbrida: significado + palabras clave (`hybrid`)** | **100%** | **100%** | **0.06 s** | **Elegida** |
| Híbrida + reordenamiento pesado en CPU (`hybrid_rerank`) | 100% | 97.2% | 14.53 s | Descartada |

**Decisión clara:** La búsqueda **híbrida** acierta el 100% de las veces en menos de una décima de segundo. Añadir el reordenamiento pesado en CPU multiplicó el tiempo por **247×** sin mejorar la calidad.

### Modelo de lenguaje (redactar la respuesta)

Evaluamos los 3 modelos **uno a la vez** sobre el mismo hardware local (RTX 4050, 6 GB de VRAM) y las mismas 22 preguntas:

| Modelo | Citas válidas | Rechaza fuera de tema | Velocidad media | Velocidad P95 | Costo local | Perfil ideal |
|---|---:|---:|---:|---:|---:|---|
| **`qwen3.5:4b`** *(sin modo razonamiento)* | 88.9% | **100%** | 3.57 s | 6.69 s | **$0** | **Equilibrio y agentes con herramientas (default)** |
| **`gemma3:4b`** | **98.6%** | **100%** | 5.01 s | 13.99 s | **$0** | **Máxima precisión de citas** |
| `llama3.2:3b` | 69.4% | **100%** | **3.27 s** | **3.47 s** | **$0** | Respuestas rápidas de bajo riesgo |

> **Hallazgo transparente:** En la primera prueba, `qwen3.5:4b` agotó el límite de 400 tokens "pensando en silencio" y devolvió `0%` de citas válidas. Al desactivar el modo razonamiento (`think: false`), pasó a **88.9%** de citas válidas y **6.69 s** P95.

---

## 3. Seguridad y riesgos actuales

- **Pruebas de seguridad:** **6/6 ataques bloqueados (100%)** y **0/4 falsos bloqueos (0%)** sobre el set inicial (`docs/safety_report.json`).
- **Limitación actual de velocidad en una sola GPU:** En la prueba completa de punta a punta (`NestJS → FastAPI → clasificador → embeddings → LLM`), una respuesta tomó **27.3 s** porque la tarjeta gráfica de 6 GB intercambia 3 modelos distintos de memoria.
  - **Mitigación para piloto real:** Usar reglas deterministas sin el clasificador pesado (`ENABLE_SAFETY_CLASSIFIER=false`), o separar los servicios en hardware/cloud dedicado.
- **Limitación de cobertura del corpus:** Hoy incluye 21 artículos públicos de Wikipedia (ES/EN, licencia CC BY-SA 4.0). Antes de uso comercial se recomienda incorporar el manual interno y programación real del box.
- **Aviso de salud:** El sistema no es médico ni sustituye a un entrenador certificado.

---

## 4. Próximo paso recomendado

Realizar un **piloto interno de 2 semanas** con entrenadores usando `qwen3.5:4b` (default) o `gemma3:4b` (si priorizan máxima precisión de citas), ampliando el corpus con las notas del box y añadiendo monitoreo continuo y CI/CD (Fase 6 opcional).
