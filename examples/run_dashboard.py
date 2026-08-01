"""Example entrypoint to launch the Streamlit dashboard for AI Portfolio Management."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))


if __name__ == "__main__":
    print("Launch the dashboard with Streamlit:")
    print("streamlit run src/ai_portfolio/dashboard_streamlit.py")
