#!/bin/bash
set -e

PG_DATA=/var/lib/postgresql/data
PG_BIN=$(ls -d /usr/lib/postgresql/*/bin | head -1)

mkdir -p /var/run/postgresql && chown postgres:postgres /var/run/postgresql

# Initialize postgres data dir on first run (external volume will be empty then)
if [ -z "$(ls -A "$PG_DATA" 2>/dev/null)" ]; then
    echo "[entrypoint] Initializing fresh postgres data dir..."
    chown -R postgres:postgres "$PG_DATA"
    su postgres -c "$PG_BIN/initdb -D $PG_DATA"

    # Bring postgres up briefly to create the app role/db, then stop it
    # (supervisord will start the long-running instance afterwards)
    su postgres -c "$PG_BIN/pg_ctl -D $PG_DATA -l /tmp/pg_init.log -w start"
    su postgres -c "$PG_BIN/psql -c \"CREATE USER trader WITH PASSWORD 'trader';\""
    su postgres -c "$PG_BIN/psql -c \"CREATE DATABASE intraday OWNER trader;\""
    su postgres -c "$PG_BIN/pg_ctl -D $PG_DATA -w stop"
fi

exec /usr/bin/supervisord -c /etc/supervisor/conf.d/supervisord.conf
