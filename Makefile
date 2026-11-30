PY := uv run python

.PHONY: data download build features baselines stat llm hybrid eval report test smoke

data: download build          ## Milestone 1: download raw data and build tidy tables

download:
	$(PY) -m twin.data.download

build:
	$(PY) scripts/build_data.py --config configs/data.yaml

features: build               ## trait scores are built with the tidy tables

test:
	uv run pytest -q

baselines:                    ## Milestone 2
	$(PY) scripts/run_baselines.py --config configs/baselines.yaml

smoke:                        ## fast end-to-end run on the 20-person smoke sample
	$(PY) scripts/run_baselines.py --config configs/baselines.yaml --smoke

stat:                         ## Milestone 3 (S3 NUTS fits take a while; caffeinate keeps the Mac awake)
	caffeinate -i $(PY) scripts/run_stat.py --config configs/stat.yaml

smoke-stat:
	$(PY) scripts/run_stat.py --config configs/stat.yaml --smoke

llm:  ## Milestone 4: released outputs (free) + evaluate cached LLM answers (paid runs: scripts/run_llm.py smoke|full)
	$(PY) scripts/run_llm.py released
	$(PY) scripts/run_llm.py evaluate

hybrid:  ## Milestone 5: free steps (paid LLM steps: scripts/run_hybrid.py traits|products --attributes|explain)
	$(PY) scripts/run_hybrid.py products
	$(PY) scripts/run_hybrid.py nested
	caffeinate -i $(PY) scripts/run_hybrid.py evaluate

report:  ## Milestone 6: results/REPORT.md from saved predictions (no refits, no LLM calls)
	caffeinate -i $(PY) scripts/make_report.py

eval:
	@echo "evaluation runs inside each milestone target (baselines, stat, llm, hybrid)"
