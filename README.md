# TFM-MLIR-GEMM-Autoscheduler

Autoscheduler para kernels GEMM sobre MLIR y CUDA. El proyecto entrena una politica de reinforcement learning que selecciona planificaciones de ejecucion y evalua el rendimiento frente a un oracle generado por barrido exhaustivo.

## Estructura del repositorio

```text
config/
  config.json          Configuracion base de entrenamiento y evaluacion
  experiments.json     Manifiesto de experimentos reproducibles
data/
  train_data.json      Problemas usados para entrenar
  test_data.json       Problemas usados para evaluar
experiments/
  runs/                Salidas generadas por cada ejecucion
src/
  experiment.py        Entrena, evalua y genera un informe por experimento
  brute_force.py       Barrido exhaustivo de schedules para construir el oracle
  training/            Entrenamiento, evaluacion y carga de problemas
  actions/             Espacio de busqueda, acciones y mascaras
  environment/         Entorno Gymnasium de entrenamiento
  transformations/     Generacion del plan MLIR
  passes/              Pases MLIR auxiliares
  utilities/           Ejecucion CUDA, logging, configuracion y DBs
```

## Requisitos

La forma recomendada de ejecutar el proyecto es con Docker, porque se necesita una combinacion concreta de MLIR, Python y bindings de CUDA.

## Instalacion

### Opcion recomendada: Dev Container

1. Abre el repositorio en VS Code.
2. Instala la extension `Dev Containers`.
3. Ejecuta `Dev Containers: Reopen in Container`.

### Opcion Docker manual

Desde la raiz del repositorio:

Bash, Linux o WSL:

```bash
docker build -t tfm-mlir-gemm-autoscheduler .
docker run --gpus all --rm -it -v "$PWD:/workspace" -w /workspace tfm-mlir-gemm-autoscheduler
```

## Configuracion

Los parametros principales estan en `config/config.json`:

- `runtime`: timeouts, numero de warmups, benchmarks y schedules baseline.
- `training`: timesteps, rutas de salida, datos de entrenamiento e hiperparametros de PPO.
- `reward`: fuente de baseline y terminos auxiliares de recompensa.
- `evaluation`: ruta de salida y datos de test.
- `observation`: features incluidas en la observacion del agente.
- `gpu`: parametros especificos de la GPU objetivo.

Los experimentos reproducibles se declaran en `config/experiments.json`. Cada entrada aplica `config_overrides` sobre `config/config.json`.

## Lanzar experimentos

Ejecuta el experimento por defecto definido en `config/experiments.json`:

```bash
python3 src/experiment.py
```

Ejecuta un experimento concreto:

```bash
python3 src/experiment.py metadata_reward
```

Experimentos disponibles actualmente:

- `baseline`
- `better_baseline`
- `multi_baseline`
- `cublas_baseline`
- `wq_reward`
- `local_memory_reward`
- `metadata_reward`
- `arithmetic_intensity_observation`
- `shared_memory_availability_observation`
- `arithmetic_intensity_shared_memory_availability_observation`

Cada ejecucion crea una carpeta en:

```text
experiments/runs/<timestamp>-<experiment>/
```

Esa carpeta contiene:

- `config.json`: configuracion resuelta usada en la ejecucion.
- `models/`: modelo entrenado.
- `tensorboard/`: logs de entrenamiento y cache de evaluaciones.
- `evaluation.json`: metricas de evaluacion.
- `report.md`: informe reproducible de la ejecucion.

## Generar el oracle con barrido exhaustivo

El barrido exhaustivo prueba todas las schedules validas para uno o varios tamanos GEMM y guarda los resultados en SQLite.

Un unico problema:

```bash
python3 src/brute_force.py --dims 512 512 7168
```

Todos los problemas de test:

```bash
python3 src/brute_force.py --all --data data/test_data.json
```

Para que los experimentos usen esos resultados como oracle, coloca los ficheros `sweep_M*_N*_K*.db` en el directorio configurado por `oracle_db_dir` en `config/experiments.json`. Por defecto:

```bash
mkdir -p db
mv sweep_*.db db/
```

## TensorBoard

Para inspeccionar el entrenamiento:

```bash
tensorboard --logdir experiments/runs/<run-id>/tensorboard
```

## Flujo de trabajo recomendado

1. Genera primero los `sweep_*.db` y colocalos en `db/`.
2. Edita o crea una entrada en `config/experiments.json`.
3. Lanza el experimento con `python3 src/experiment.py <nombre_experimento>`.
4. Revisa `experiments/runs/<run-id>/report.md`.
5. Compara `evaluation.json` entre ejecuciones.

## Licencia

Este proyecto esta distribuido bajo la licencia indicada en `LICENSE`.
