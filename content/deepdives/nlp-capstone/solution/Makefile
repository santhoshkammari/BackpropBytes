.PHONY: test demo triage clean

test:
	python -m pytest -q

demo:
	python -m complaints.cli demo --data data/sample.jsonl

triage:
	python -m complaints.cli triage "On March 3, 2025 Acme Bank charged my credit card \$450 twice. I want a refund."

clean:
	rm -rf .pytest_cache __pycache__ */__pycache__
