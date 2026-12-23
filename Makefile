PYTHON ?= python

.PHONY: install test reproduce audit report lint clean

install:
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m pytest

reproduce:
	$(PYTHON) experiments/run_all.py

audit:
	$(PYTHON) experiments/audit.py --rerun

report:
	cd report && pdflatex -interaction=nonstopmode -halt-on-error report.tex \
	  && pdflatex -interaction=nonstopmode -halt-on-error report.tex \
	  && pdflatex -interaction=nonstopmode -halt-on-error report.tex

lint:
	ruff check .
	mypy

clean:
	rm -f report/*.aux report/*.log report/*.out report/*.bbl report/*.blg
