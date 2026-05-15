PY := python3
RAW := data/raw
N ?= 10
SEED ?= 7
export MPLCONFIGDIR ?= /tmp/mplcache

.PHONY: all data run demo clean

all: demo

data:
	mkdir -p $(MPLCONFIGDIR)
	$(PY) src/synth_data.py --out $(RAW) --n $(N) --seed $(SEED)

run:
	mkdir -p $(MPLCONFIGDIR) outputs
	$(PY) src/run_pipeline.py

demo: data run
	@echo
	@echo "Outputs:"
	@ls outputs/

clean:
	rm -rf $(RAW) data/ground_truth data/manifest.csv outputs
