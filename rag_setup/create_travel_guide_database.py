"""Convert the sample travel guide CSV into plain-text RAG documents."""

import csv
from pathlib import Path


def create_travel_guide_text_database(csv_path: str, output_path: str) -> int:
    """Write one searchable text document for each destination guide."""
    documents: list[str] = []
    with open(csv_path, encoding="utf-8", newline="") as guide_file:
        for row in csv.DictReader(guide_file):
            documents.append(
                "\n".join(
                    (
                        f"Destination: {row['destination']}",
                        f"Topic: {row['topic']}",
                        f"Guide: {row['guide']}",
                        f"Source: {row['source_url']}",
                        "This sample note is not current travel advice.",
                    )
                )
            )

    with open(output_path, "w", encoding="utf-8") as output_file:
        output_file.write("\n\n---\n\n".join(documents))
    return len(documents)


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data"
    output_path = data_dir / "travel_guide_database.txt"
    document_count = create_travel_guide_text_database(
        str(data_dir / "travel_guides.csv"),
        str(output_path),
    )
    print(f"Wrote {document_count} guide documents to {output_path}.")
