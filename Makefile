# One-command setup. Run `make` for everything, or the individual targets.
PY := .venv/bin/python
HF := HuggingFaceTB

.PHONY: all venv models models-big convert test clean

all: venv models test

venv: .venv/.installed
.venv/.installed: requirements.txt requirements-dev.txt
	python3 -m venv .venv
	.venv/bin/pip install -q -r requirements-dev.txt
	touch $@

# SmolLM2-135M (270 MB): enough for the tests and the first steps in DOC.md.
models: venv
	$(PY) -c "from huggingface_hub import snapshot_download as d; d('$(HF)/SmolLM2-135M-Instruct', local_dir='models/SmolLM2-135M-Instruct', allow_patterns=['*.json','*.safetensors','*.txt'])"

# SmolLM2-1.7B (3.4 GB): the model used for all performance numbers from step 2 on (DOC.md).
models-big: venv
	$(PY) -c "from huggingface_hub import snapshot_download as d; d('$(HF)/SmolLM2-1.7B-Instruct', local_dir='models/SmolLM2-1.7B-Instruct', allow_patterns=['*.json','*.safetensors','*.txt'])"

# Pre-quantized, mmap-able files (DOC.md, step 4) in every format, for whichever models are present.
convert: venv
	for m in models/SmolLM2-135M-Instruct models/SmolLM2-1.7B-Instruct; do \
	  [ -d $$m ] && for f in f32 bf16 q8_0 q4_0; do $(PY) -m engine.llmq $$m $$f; done; \
	done; true

test: venv
	$(PY) -m pytest -q tests

clean:
	$(MAKE) -C kernels clean
