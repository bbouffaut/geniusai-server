FROM pgvector/pgvector:pg16

ENV POSTGRES_USER=admin
ENV POSTGRES_PASSWORD=superuserpassword

# The pgvector image ships the upstream PostgreSQL entrypoint, which supports
# running as the built-in `postgres` user (it skips its gosu re-exec when the
# process is already unprivileged).
USER postgres

EXPOSE 5432