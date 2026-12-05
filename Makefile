.PHONY: install ingest validate features train evaluate dvc-version test clean

install:
	python -m pip install -e .

ingest:
	python -m src.data.ingestion

validate:
	python -m src.data.validation

features:
	python -m src.features.engineering

train:
	python -m src.models.train

evaluate:
	python -m src.models.evaluate

dvc-version:
	python -m src.data.snapshots

test:
	python -m pytest -q

clean:
	python -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('data/processed','mlruns','mlartifacts','models/artifacts','evidence')]"
