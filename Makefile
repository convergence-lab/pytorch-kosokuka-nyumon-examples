PYTHON ?= python3
DATA ?= data/aozora.jsonl
DEVICE ?= cuda
SEEDS ?= 11 23 37
export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))
.PHONY: data train-classifiers train-lm distill quant tensorrt inference figures
data:
	$(PYTHON) scripts/prepare_data.py --output $(DATA)

train-classifiers:
	@set -e; for seed in $(SEEDS); do \
	  $(PYTHON) -m pytorch_book.train $(DATA) --device $(DEVICE) --seed $$seed --output runs/teacher-$$seed.pt; \
	  $(PYTHON) -m pytorch_book.train $(DATA) --device $(DEVICE) --student --seed $$seed --output runs/student-$$seed.pt; \
	  $(PYTHON) -m pytorch_book.train $(DATA) --device $(DEVICE) --student --seed $$seed --teacher runs/teacher-$$seed.pt --output runs/student-kd-$$seed.pt; \
	done

train-lm:
	$(PYTHON) -m pytorch_book.train $(DATA) --task lm --device $(DEVICE) --output runs/lm.pt

distill:
	@set -e; for seed in $(SEEDS); do \
	  $(PYTHON) examples/09_distillation/run.py --device $(DEVICE) --data $(DATA) --checkpoints runs/teacher-$$seed.pt runs/student-$$seed.pt runs/student-kd-$$seed.pt --output results/distill-$$seed.json; \
	done

quant:
	$(PYTHON) examples/10_quantization/run.py --device $(DEVICE) --data $(DATA) --checkpoints runs/lm.pt --output results/quant.json

tensorrt:
	$(PYTHON) examples/11_tensorrt/run.py --device $(DEVICE) --data $(DATA) --checkpoint runs/student-kd-11.pt --output results/tensorrt.json

inference:
	$(PYTHON) examples/12_inference/run.py --device $(DEVICE) --prompt "山の向こうには" --with-compile --checkpoints runs/lm.pt --output results/inference.json

figures:
	$(PYTHON) scripts/plot_results.py --results results --output figures
