#!/bin/sh
# loop            back up once a day (what the "backup" service runs)
# now             back up once
# check           exit 1 if the newest backup is older than 36 hours
# list            show the backups
# restore <name>  put one back; stop backend, worker and chromadb first (docs/PRODUCTION.md)
set -eu
umask 077
DIR=/backups
NAME='20[0-9][0-9]-[0-9][0-9]-[0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]'

age() { # seconds since the last good backup
  last=$(cat /status/last_success 2>/dev/null || echo 0)
  echo $(( $(date +%s) - last ))
}

backup() {
  name=$(date -u +%Y-%m-%d_%H%M%S)
  tmp="$DIR/.partial-$name"
  rm -rf "$DIR"/.partial-*
  mkdir -p "$tmp" /tmp/chroma
  pg_dump -Fc -f "$tmp/db.dump"
  pg_restore -l "$tmp/db.dump" >/dev/null
  tar czf "$tmp/uploads.tgz" -C /src/uploads .
  tar czf "$tmp/data.tgz" -C /src/data .
  # Vector files first, then the database: Chroma replays what the files lack.
  tar czf "$tmp/chroma-files.tgz" -C /src/chroma --exclude './chroma.sqlite3*' .
  rm -f /tmp/chroma/*
  if [ -f /src/chroma/chroma.sqlite3 ]; then
    sqlite3 /src/chroma/chroma.sqlite3 ".timeout 60000" ".backup /tmp/chroma/chroma.sqlite3"
    [ "$(sqlite3 /tmp/chroma/chroma.sqlite3 'PRAGMA integrity_check')" = ok ]
  fi
  tar czf "$tmp/chroma-db.tgz" -C /tmp/chroma .
  rm -f /tmp/chroma/*
  mv "$tmp" "$DIR/$name"
  date +%s > /status/last_success
  chmod 644 /status/last_success
  echo "backup $name done ($(du -sh "$DIR/$name" | cut -f1))"
  prune
}

prune() { # older than BACKUP_KEEP_DAYS, but never the newest 3
  # shellcheck disable=SC2086
  (cd "$DIR" && ls -d $NAME 2>/dev/null | sort -r | tail -n +4) | while read -r old; do
    if [ -n "$(find "$DIR/$old" -maxdepth 0 -mtime "+${BACKUP_KEEP_DAYS:-14}")" ]; then
      rm -rf "${DIR:?}/$old" && echo "removed old backup $old"
    fi
  done
}

restore() {
  from="$DIR/${1:?name of the backup, see: list}"
  for f in db.dump uploads.tgz data.tgz chroma-files.tgz chroma-db.tgz; do
    [ -s "$from/$f" ] || { echo "$from/$f is missing: nothing was changed"; exit 1; }
  done
  users=$(psql -Atc "select count(*) from pg_stat_activity where datname=current_database() and pid<>pg_backend_pid()")
  [ "$users" = 0 ] || { echo "The app is still running. First: docker compose stop backend worker chromadb"; exit 1; }
  echo "saving the current state first"
  backup
  psql -q -v ON_ERROR_STOP=1 -c 'drop schema public cascade; create schema public;'
  pg_restore --no-owner --exit-on-error -d "$PGDATABASE" "$from/db.dump"
  for v in uploads data chroma; do find "/src/$v" -mindepth 1 -delete; done
  tar xzf "$from/uploads.tgz" -C /src/uploads
  tar xzf "$from/data.tgz" -C /src/data
  tar xzf "$from/chroma-files.tgz" -C /src/chroma
  tar xzf "$from/chroma-db.tgz" -C /src/chroma
  echo "restored $1. Now: docker compose up -d"
}

case "${1:-loop}" in
  loop)
    while :; do
      if [ "$(age)" -ge 86400 ]; then
        sh "$0" now || echo "BACKUP FAILED, trying again in 10 minutes"
      fi
      sleep 600 & wait $!
    done ;;
  now) backup ;;
  check) [ "$(age)" -lt 129600 ] ;;
  list) (cd "$DIR" && du -sh $NAME 2>/dev/null) || echo "no backups yet" ;;
  restore) restore "${2:-}" ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
