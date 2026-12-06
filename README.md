# MA Thesis

Experiments for predicting missing event and object properties, object records, and relationship endpoints in object-centric event logs, using SAP RPT and DVIDEO.

## 1. Clone the code and DVIDEO

Install **Git** and **Python 3.12**, then run:

```bash
git clone --recurse-submodules https://github.com/jyt0708/MA_Thesis.git
cd MA_Thesis
```

This also downloads [DVIDEO](https://gitlab.lrz.de/ucc-research/coopis-dvideo) into `coopis-dvideo/` at the version recorded by this repository. If you already cloned without submodules, run:

```bash
git submodule update --init --recursive
```

Run all remaining commands from the `MA_Thesis` directory.

## 2. Create a Python environment

```bash
python -m venv .venv
```

Activate it using the command for your terminal:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

## 3. Install dependencies and SAP RPT

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install git+https://github.com/SAP-samples/sap-rpt-1-oss.git
```

The last command installs SAP RPT and its dependencies directly from its source repository. See the [SAP installation guide](https://github.com/SAP-samples/sap-rpt-1-oss#requirements).

The DVIDEO structural checks used here are imported from `coopis-dvideo/detection/`. Their Python dependencies are included in `requirements.txt`; they do not require a separate DVIDEO installation or an LLM server.

## 4. Enable model downloads

Create a Hugging Face account, then authenticate:

```bash
hf auth login
```

Follow the prompts; a read-access token is sufficient. See [Hugging Face authentication](https://huggingface.co/docs/huggingface_hub/quick-start#authentication).

SAP RPT downloads and caches model files when first initialized. You do not need to download weights manually. This project selects `2025-11-04_sap-rpt-one-oss.pt` in [model_api.py](src/main/model_api.py). Allow internet access for the first inference run.

A newer SAP RPT version can be integrated through the shared `model_api.py`, so prediction scripts can keep the same model interface. For a compatible checkpoint, update `ModelConfig.checkpoint`; versions with a different API or architecture require updating the adapter and factory, as described in [the model guide](src/main/README_model_api.md).

A GPU is recommended for inference. If memory is limited, start with context size `2048` and bagging `1`, as suggested in the [SAP usage guide](https://github.com/SAP-samples/sap-rpt-1-oss#basic-usage).

## 5. Check the setup

This checks imports without loading model weights or running predictions:

```bash
python -c "import sap_rpt_oss; from src.main.relations import predict_o2o_with_dvideo; print('Setup OK')"
```

## 6. Use the included data and choose an experiment

`Logistics/` and `Manufacturing/` each contain two example logs, their corresponding CSV tables, and initial evaluation results. You can use these files to start running experiments.

To generate more synthetic logs, use CPN Tools to run the corresponding simulation model. Save the new logs under `Logistics/` or `Manufacturing/`, then convert them into CSV tables using `src/main/json_to_csv.py`.

| Location | Purpose |
|---|---|
| `src/main/events/` | Event type, timestamp, and attribute predictions |
| `src/main/objects/` | Object reconstruction, type, and attribute predictions |
| `src/main/relations/` | E2O and O2O relationship predictions |
| `src/main/json_to_csv.py` | Convert OCEL logs into CSV tables |

Set the input paths and log numbers in `json_to_csv.py` before converting your logs. Then check the selected prediction script's input paths and settings before running it.

For logistics constraints, use the original logs before masking relationships:

```bash
python src/main/container_logistics_constraints/generate_o2o_constraints.py --input-dir Logistics --domain logistics
```

This writes YAML files to `Logistics/container_logistics_constraints/`. For the DVIDEO workflow, see [evaluation instructions](src/main/README_evaluate_dvideo_o2o.md). For prediction commands and model settings, see [the model guide](src/main/README_model_api.md).
