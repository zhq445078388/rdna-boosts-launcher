"""Allow `python -m rdna_launcher` invocation."""

from .main import main

if __name__ == "__main__":
    raise SystemExit(main())
