# bgusttrainer 🚀

**Motor de MLOps y Entrenamiento Acelerado de Deep Learning Nativo en Rust.**

`bgusttrainer` es el módulo de MLOps y entrenamiento del ecosistema **bgust**. Diseñado para realizar ajuste fino (fine-tuning), entrenamiento e inferencia local de modelos de lenguaje y visión computacional de manera altamente eficiente. Utiliza hardware local a través de APIs de GPU nativas sin depender de runtimes externos pesados como Python, logrando una huella de memoria reducida y velocidad industrial.

---

## 🌟 Características Clave

*   **Entrenamiento y Cómputo con Burn Framework:**
    *   Construido sobre **Burn**, la biblioteca nativa de Deep Learning en Rust de próxima generación.
    *   Soporte multioback-end con aceleración por hardware mediante **WGPU** (WebGPU para Vulkan/Metal/DX12), logrando entrenamiento acelerado por GPU en Linux de manera portátil.
*   **Orquestación de Pipelines de Datos con Kafka & SurrealDB:**
    *   Consumo asíncrono y distribuido de batches de entrenamiento y validación desde colas de **Kafka** (`rdkafka`).
    *   Almacenamiento transaccional de metadatos de entrenamiento, datasets estructurados y checkpoints en **SurrealDB**.
*   **Gestión y Versionado en S3 / MinIO:**
    *   Carga y descarga automatizada de artefactos de modelos, checkpoints y datasets masivos utilizando **AWS S3 SDK** nativo en Rust.
*   **Integración con MLFlow:**
    *   Registro en tiempo real de métricas de entrenamiento (pérdida, precisión, learning rate) en servidores de telemetría **MLFlow**.

---

## 🏗️ Arquitectura de MLOps

```
               [ Pipeline de Datos (Kafka / S3) ]
                              │
                              ▼
                   [ Almacenamiento Local ]
             - SurrealDB (Metadatos & Checkpoints)
             - MinIO / S3 (Modelos & Datasets)
                              │
                              ▼
                    [ bgusttrainer Core ]
        ┌─────────────────────┴─────────────────────┐
        ▼                                           ▼
 [ Burn DL Engine (WGPU) ]                  [ MLFlow Logger ]
  - Loop de Entrenamiento (GPU)              - Telemetría en tiempo real
  - Inferencia Local (Tokenizers)            - Registro de métricas
```

---

## 🚀 Requisitos e Instalación

### Requisitos Previos

*   [Rust](https://rustup.rs/) (Edición 2021, v1.75+)
*   Controladores gráficos actualizados (Vulkan / Mesa) para soporte de aceleración GPU mediante WGPU.

### Pasos

1.  **Clonar el repositorio:**
    ```bash
    git clone https://github.com/B-GUST/bgusttrainer.git
    cd bgusttrainer
    ```

2.  **Compilar el motor:**
    ```bash
    cargo build --release
    ```

---

## 🛠️ Modos de Uso

### 1. Iniciar un Bucle de Entrenamiento
Ejecuta el entrenamiento local consumiendo un dataset de SurrealDB o un bucket S3:
```bash
cargo run --release -- --mode train --dataset s3://bgust-datasets/nlp-corpus
```

### 2. Ejecutar Inferencia de Prueba
Prueba la carga de un checkpoint local e inferencia utilizando el tokenizer configurado:
```bash
cargo run --release -- --mode infer --model-path ./models/nlp-core --prompt "El pipeline de NLP"
```

---

## 🐳 Dockerización (Entornos de Cómputo)

El proyecto cuenta con un **Dockerfile** optimizado para entornos de GPU con soporte OpenCL/Vulkan:

```bash
docker build -t bgust/bgusttrainer:latest .
```

---

## 📜 Licencia y Créditos

Este proyecto se distribuye bajo la licencia MIT. Consulta el archivo `CREDITS.md` en el repositorio para ver la atribución correspondiente a las bibliotecas de terceros utilizadas (Burn, Tokio, SurrealDB, Kafka).
