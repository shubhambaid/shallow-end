# Shallow End. Heavy targets run on the Mac mini via scripts/remote.sh (tmux, logged, resumable).
R := scripts/remote.sh
SIZE ?= S

.PHONY: help setup test remote-setup models data splits reference floor queues status supervisor sync-results floor-report ls

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

setup: ## local analysis environment
	uv sync

test: ## metric tests (boundary F1 checked against Depth Pro's implementation)
	uv run --with pytest python -m pytest -q tests

remote-setup: ## pinned environment on the Mac (uv, Python 3.12, torch 2.15, coremltools 9.0, mlx)
	$(R) sync && $(R) sh 'uv sync --frozen --extra mac'

models: ## download pinned weights and Apple's Core ML packages, record sha256
	$(R) run dl_models -- python scripts/download_models.py

data: ## download KITTI val_selection and Sintel, record sha256
	$(R) run dl_data -- python -I scripts/download_data.py kitti_val_selection sintel_depth sintel_complete

splits: ## fixed evaluation subsets (committed in configs/splits)
	$(R) sh 'python -m shallowend.datasets'

reference: ## Phase 0 reference checks (weights CDN vs HF, official example, CLI)
	$(R) run reference -- sh -c 'python -m shallowend.reference_check weights && python -m shallowend.reference_check example S B L H'

floor: ## Phase 0 noise floor for SIZE (default S)
	$(R) run floor_$(SIZE) -- python -m shallowend.floor $(SIZE)

queues: ## register the chained, supervised phase queues (0 -> 1 -> 2 -> 3 -> 4A) on the Mac
	for q in 0 1 2 3 4; do $(R) run q_phase$$q -- bash scripts/queue_phase$$q.sh; done

status: ## supervised jobs on the Mac (done / running / waiting / gave up)
	$(R) status

supervisor: ## install the launchd agent that relaunches unfinished jobs (at login and every 5 min)
	$(R) sync && $(R) sh 'bash scripts/jobs.sh install-agent'

floor-report: ## floor summary table (results/phase0-floor/summary.csv)
	uv run python -m shallowend.report_floor

sync-results: ## pull result JSON/CSV from the Mac
	bash scripts/sync_results.sh

ls: ## tmux sessions on the Mac
	$(R) ls
