# Rusalka core code

Core forecasting code extracted from source commit `2ae00f7`.

- `main_model.py`, `diff_models.py`: forecasting model and diffusion backbone.
- `dataset_forecasting.py`, `data_provider/`: dataset loading code.
- `exe_forecasting.py`: training and evaluation entry point.
- `utils/`: entry-point dependencies and current SymDiff text-state, control, anchor and point-head modules.
- `config/`: mainline runtime profiles and the univariate backbone profile.

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Supply the Time-MMD dataset separately. For profiles with text conditioning, place BERT weights and tokenizer files in `bert-base-uncased/`; the loader uses local files. Qwen extraction utilities likewise require externally supplied model files.

From this directory:

```bash
python exe_forecasting.py \
  --root_path /path/to/Time-MMD-main \
  --data_path Traffic/Traffic.csv \
  --config traffic_36_12_mainline.yaml \
  --seq_len 36 --pred_len 12 --text_len 36 --freq m \
  --guide_w 1.0
```

This export contains source and runtime configuration only. Dataset contents, pretrained weights, experiment orchestration, archived outputs and benchmark results are not distributed. The archived v3 experiment pipeline is therefore not an entry point of this export. The historical report donor helper lives in `utils/report_donors.py` so the text-state module does not depend on an experiment script.

## Acknowledgements

Based on CSDI, Time-LLM, MM-TSF and Autoformer. See `LICENSE`.
