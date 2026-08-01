def test_import_package():
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    import ai_portfolio
    assert hasattr(ai_portfolio, "__version__")
