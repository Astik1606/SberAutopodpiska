.PHONY: setup test api notebook

setup:
	python -m pip install -r requirements-dev.txt

test:
	pytest -q

api:
	uvicorn app:app --reload

notebook:
	python -m pip install -r requirements-notebook.txt
	jupyter notebook final.ipynb
