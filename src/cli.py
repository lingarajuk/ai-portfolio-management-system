"""Minimal CLI to run quick tasks during development."""
from argparse import ArgumentParser
import sys
import os

def main():
    parser = ArgumentParser()
    parser.add_argument("command", nargs="?", default="demo")
    args = parser.parse_args()
    if args.command == "demo":
        demo = os.path.join(os.path.dirname(__file__), "..", "examples", "run_demo.py")
        demo = os.path.abspath(demo)
        print("Run demo:", demo)
        import runpy
        runpy.run_path(demo, run_name="__main__")

if __name__ == "__main__":
    main()
