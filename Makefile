.PHONY: install data experiments drift wpa all test app

install:
	pip install -e ".[app,dev]"

data:
	python scripts/build_dataset.py

experiments:
	python scripts/run_experiments.py

drift:
	python scripts/drift_study.py

wpa:
	python scripts/wpa_report.py

all: data experiments drift wpa

test:
	pytest -q

app:
	streamlit run app/streamlit_app.py
