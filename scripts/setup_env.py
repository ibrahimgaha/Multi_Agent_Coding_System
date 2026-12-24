"""Create a local .env with random secrets without overwriting an existing file."""

from pathlib import Path
from secrets import token_hex

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in ("postgres", "clickhouse", "minio", "auth", "salt", "encryption"):
        template = template.replace(f"replace-{name}", token_hex(32))
    try:
        with (ROOT / ".env").open("x", encoding="utf-8") as output:
            output.write(template)
    except FileExistsError:
        raise SystemExit(".env already exists; leaving it unchanged.") from None
    print("Created .env with local secrets.")


if __name__ == "__main__":
    main()
