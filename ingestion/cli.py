"""CLI entrypoint: `python -m ingestion.cli index <folder>`."""

import time

import typer
from dotenv import load_dotenv
from rich.console import Console

from . import config
from .loader import load_documents
from .postprocess import process_documents
from .store import store_documents

load_dotenv()

app = typer.Typer()
console = Console()


@app.callback()
def main() -> None:
    """Ingestion pipeline CLI."""


@app.command()
def index(
    folder: str = typer.Argument(
        config.DEFAULT_TARGET_FOLDER,
        help="Path to the codebase folder to index.",
    ),
) -> None:
    """Load, split, embed, and store every file under FOLDER into Qdrant."""
    start = time.time()

    console.print(f"[bold]Loading and splitting[/bold] {folder} ...")
    documents = load_documents(folder)
    console.print(f"  {len(documents)} raw chunks from loader")

    documents = process_documents(documents)
    console.print(f"  {len(documents)} chunks after post-processing")

    console.print(
        f"[bold]Embedding and storing[/bold] into Qdrant collection "
        f"'{config.COLLECTION_NAME}' ..."
    )
    store_documents(documents)

    elapsed = time.time() - start
    files = {d.metadata.get("file_path") for d in documents}
    console.print(
        f"[green]Done[/green] — {len(files)} files, {len(documents)} chunks, "
        f"{elapsed:.1f}s"
    )


if __name__ == "__main__":
    app()
