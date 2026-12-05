# Design Decisions

## D6: Docker PostgreSQL host port (5433)
- **What**: Mapped Docker `db` service to `5433:5432` instead of `5432:5432`.
- **Why**: Local Windows PostgreSQL 18 (`postgresql-x64-18`) is already running on `localhost:5432`, causing connection/auth collisions.
- **Alternatives**: Stop the local PostgreSQL 18 service. Using `5433` avoids interfering with any existing local databases.

## D6: Manifest typo fixes from `data/raw/store.csv`
- **What**: Corrected `rti_2000` (year `2000`) to `rti_2005` (year `2005`), `mv_1988` year `2988` to `1988`, and `pocso_2012` short_name `posco act` to `pocso act` in `data/manifest.csv`.
- **Why**: To match the actual PDF filenames in `data/raw/` (`rti_2005.pdf`, `mv_1988.pdf`, `pocso_2012.pdf`) and accurate enactment years.
- **Alternatives**: Rename the PDFs to match the typos; fixing the manifest metadata is cleaner and preserves canonical Act IDs.

## D6: `Section` model additions (`is_repealed`, `footnotes`)
- **What**: Added `is_repealed: bool = False` and `footnotes: list[str] = []` with defaults to `Section` in `lexrag/types.py`.
- **Why**: To separate bottom-of-page statutory footnotes (detected by font size and page y-position) from section body text, and to flag repealed/omitted sections so they can be excluded from indexing (T07) and candidate question generation (T05).
- **Alternatives**: Dropping footnotes completely or filtering repealed sections during chunking; storing them on `Section` keeps raw parsed metadata auditable while preserving backwards compatibility.
