"""Small demo showing safe imports and a sample call."""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

def main():
    try:
        import ai_portfolio
        print("ai_portfolio version:", ai_portfolio.__version__)
        # demo market data
        try:
            from ai_portfolio import market_data
            df = market_data.fetch_history("AAPL", period="1mo")
            print("AAPL rows:", len(df))
        except Exception as e:
            print("market data demo skipped:", e)
    except Exception as e:
        print("Failed to import ai_portfolio package:", e)

    print("Demo finished — install requirements and run full examples.")

if __name__ == "__main__":
    main()
