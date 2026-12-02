"""Console entry point, with a useful message when training extras are not installed."""

import sys


def main() -> int:
    try:
        from .cli import main as cli_main
    except ModuleNotFoundError as error:
        print(
            f"Missing dependency {error.name!r}. The CLI needs the training extras:\n"
            "  pip install 'llm-to-ml-distiller[train]'",
            file=sys.stderr,
        )
        return 2
    return cli_main()
