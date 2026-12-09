"""Run the scientific application without an HTTP server."""

from pfas.app.cli import main_from_argv

if __name__ == "__main__":
    raise SystemExit(main_from_argv())
