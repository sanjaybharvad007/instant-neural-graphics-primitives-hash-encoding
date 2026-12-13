.PHONY: help install test lint train analyze report all viewer viewer-test clean

help:
	@echo "make install      install Python dependencies"
	@echo "make test         run the Python test suite"
	@echo "make lint         pyflakes over the package and tests"
	@echo "make train        train all 66 runs (cached)"
	@echo "make analyze      run the eight experiments over the trained runs"
	@echo "make report       regenerate figures, tables and viewer data"
	@echo "make all          train + analyze + report"
	@echo "make viewer       build the training viewer and serve it on :8000"
	@echo "make viewer-test  type-check and test the viewer"

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

lint:
	python -m pyflakes ingp tests scripts

train:
	python -m ingp train

analyze:
	python -m ingp analyze

report:
	python -m ingp report

all:
	python -m ingp all

viewer:
	cd viewer && npm install && npm run data && npm run build && python -m http.server 8000

viewer-test:
	cd viewer && npm install && npm test

clean:
	rm -rf runs viewer/dist viewer/node_modules .pytest_cache
