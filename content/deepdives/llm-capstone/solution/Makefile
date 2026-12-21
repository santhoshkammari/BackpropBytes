.PHONY: test demo data clean

test:
	python3 -m pytest -q

demo:
	python3 demo.py

data:
	python3 data/fetch_sample.py

clean:
	rm -rf .pytest_cache __pycache__ tinylm/__pycache__ tests/__pycache__
