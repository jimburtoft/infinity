# infinity-v3-neuron: AWS Neuron backend for Infinity v3

A [Python backend](../docs/python-backend.md) plugin that runs Infinity v3 models on AWS Trainium2
NeuronCores. Infinity keeps the HTTP API, tokenization, batching and post-processing; this plugin
places one model replica per NeuronCore (or per group of cores) and dispatches batches to a model executor.

The package is the runtime layer only. Model families add an executor module and register it; this keeps
placement, process layout and the backend contract in one place.

## What the plugin provides

- **Placement.** `process_groups` starts one child process per replica and pins it to its logical NeuronCores
  with `NEURON_RT_VISIBLE_CORES` (and `NEURON_LOGICAL_NC_CONFIG` when `lnc` is set) before the child starts. The
  router process never initializes the Neuron runtime. Replicas own `cores_per_replica` consecutive cores, so
  tensor-parallel models can take 2, 4, 8 or more cores per replica.
- **Discovery.** `capabilities` counts logical cores with `neuron-ls`, which does not initialize the runtime.
- **Executor selection.** `create_executor` picks the executor from `--python-config` `"model"` or by asking each
  registered executor whether it recognizes the checkpoint, then constructs it inside the pinned child with
  Infinity's factory arguments plus `config` (the parsed `--python-config`) and `placement` (this child's cores).
- **Typed decisions.** Executors can serve Infinity's `decide` route for every typed-decision protocol; see
  "Typed decisions" in [`docs/python-backend.md`](../docs/python-backend.md) for the payload and the expected
  output rows.

## Requirements

- An AWS Trainium2 instance with the Neuron driver and runtime (tested on the Neuron Deep Learning AMI, SDK 2.34,
  with its torch-neuronx virtual environment). Other Neuron instance types are untested.
- The router built with the Python backend.

## Build and install

```bash
cd libs/infinity-v3
cargo build --release --locked -p infinity_v3-router --no-default-features --features python-backend,http
pip install --target ~/infinity-plugins --no-deps ./python ./python-neuron
```

## Serve

```bash
export INFINITY_PYTHONPATH=~/infinity-plugins
./target/release/infinity_v3 --model-id /models/<model> --backend python-backend \
  --python-config '{"backend":"neuron","lnc":1}' --port 8000
```

## Configuration (`--python-config` keys)

| Key | Default | Meaning |
|---|---|---|
| `model` | detected | Executor name |
| `lnc` | host default | Logical NeuronCore size (`1` or `2` on Trainium2) |
| `cores` | all visible | Logical cores to use |
| `cores_per_replica` | executor default (usually 1) | Consecutive logical cores owned by one replica; a power of two |
| `core_offset` | `0` | First logical core; a multiple of `cores_per_replica` |

Executors add their own keys.

## Adding a model executor

```python
# my_models/plugin.py
from infinity_v3_neuron import register_executor

def detect(model_path):
    return os.path.exists(os.path.join(model_path, "my_model_config.json"))

register_executor("my-model", "my_models.executor:MyExecutor", detect=detect, cores_per_replica=1)
```

The executor class follows the Python backend executor protocol (`submit(route, response, payload)`,
`healthy()`, `close()`). It receives the factory keywords documented in `docs/python-backend.md`, plus `config`
and `placement`. Executors should compile every shape they can be asked for during construction or warmup:
a cold Neuron compile inside Infinity's per-batch inference deadline fails the replica pool.

`infinity_v3_neuron.echo` (`"model": "echo"`) is a CPU test executor for the decide route.

## Tests

```bash
cd libs/infinity-v3
PYTHONPATH=python-neuron:python python -m unittest discover -s python-neuron/tests
INFINITY_PYTHONPATH=<site-packages with both packages> INFINITY_PYTHON_DECISION_MODEL=/tmp \
INFINITY_PYTHON_CONFIG='{"backend":"neuron","model":"echo"}' \
  cargo test --locked -p infinity-v3-backend-python --test python_smoke
```
