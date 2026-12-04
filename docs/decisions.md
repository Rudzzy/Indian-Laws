# Design Decisions

## D6: Docker PostgreSQL host port (5433)
- **What**: Mapped Docker `db` service to `5433:5432` instead of `5432:5432`.
- **Why**: Local Windows PostgreSQL 18 (`postgresql-x64-18`) is already running on `localhost:5432`, causing connection/auth collisions.
- **Alternatives**: Stop the local PostgreSQL 18 service. Using `5433` avoids interfering with any existing local databases.
