#!/bin/sh
# Creates .env from .env.example if needed and fills in missing passwords.
# Safe to run again: it never changes a value that is already set.
set -eu
cd "$(dirname "$0")/.."
umask 077
[ -f .env ] || cp .env.example .env

add() { # add NAME VALUE, unless NAME already has one
  if grep -qE "^$1=.+" .env; then echo "kept    $1"; return; fi
  sed "/^$1=[[:space:]]*\$/d" .env > .env.new
  printf '%s=%s\n' "$1" "$2" >> .env.new
  mv .env.new .env
  echo "created $1"
}
secret() { od -An -N32 -tx1 /dev/urandom | tr -d ' \n'; }

# a missing newline at the end would glue two settings together
[ -z "$(tail -c1 .env)" ] || echo >> .env
add POSTGRES_PASSWORD "$(secret)"
add NEXUSRAG_SECRET_KEY "$(secret)"
add MCP_HTTP_TOKEN "$(secret)"
add GRAFANA_ADMIN_PASSWORD "$(secret)"
add NEXUSRAG_AUTH_MODE required
echo "Keep a copy of .env in a safe place: without NEXUSRAG_SECRET_KEY, saved API keys in a backup cannot be read."
