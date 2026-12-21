#!/usr/bin/env python3
"""Write the evaluation report: python run_eval.py [--k 3] [--limit N]"""
import sys

from desk.evaluate import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
