"""Entry point for the packaged desktop app (PyInstaller)."""
import multiprocessing

from lumen.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()   # a library starting a helper process must not start Lumen again
    main()
