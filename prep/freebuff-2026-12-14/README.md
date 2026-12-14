# Prep branch — 2026-12-14

Do NOT merge this branch. It only carries patch bytes for another machine.

## What is here

`parts/00.txt` .. `parts/09.txt` are ONE base64 stream, cut into 1800-byte
pieces in order. Together they are a gzip tar of five `git format-patch` files
for `origin/main` (`029dcc5`), fixing #385, #374, #375, #384.

## Decode

```sh
git fetch origin prep/freebuff-2026-12-14
git show origin/prep/freebuff-2026-12-14:prep/freebuff-2026-12-14/README.md >/dev/null
mkdir -p /tmp/prep-parts
for i in 00 01 02 03 04 05 06 07 08 09; do
  git show "origin/prep/freebuff-2026-12-14:prep/freebuff-2026-12-14/parts/$i.txt" > "/tmp/prep-parts/$i.txt"
done
cat /tmp/prep-parts/*.txt | tr -d '\r\n' | base64 -d > /tmp/series.tar.gz
sha256sum /tmp/series.tar.gz
# expect d1bc521619a1e24b3232e260bcfeee153a93bf0a6487e2992bf84ee55c161108
mkdir -p /tmp/series && tar xzf /tmp/series.tar.gz -C /tmp/series
ls /tmp/series
```

Expect five files: `0001-*.patch` .. `0005-*.patch`.

`series.tar.gz.b64` at the root of this folder is corrupt. Ignore it; a later
commit deletes it.

## Docs branch

`docs/agent-autonomy` has `docs/AGENT-AUTONOMY.md`. It still needs the
`AGENTS.md` edit (protected path, so it is done by the other harness).
