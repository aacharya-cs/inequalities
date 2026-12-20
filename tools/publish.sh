#!/bin/sh
# Publish Mastering-Inequalities.pdf to the gh-pages branch (browser-viewable link)
# and to the v1.0 release (download link). Run via `make release`.
set -e
cd "$(dirname "$0")/.."
PDF="$PWD/Mastering-Inequalities.pdf"
TMP=$(mktemp -d)
git clone -q --branch gh-pages --single-branch "$(git remote get-url origin)" "$TMP"
cp "$PDF" "$TMP/Mastering-Inequalities.pdf"
cd "$TMP"
git add Mastering-Inequalities.pdf
git commit -qm "Update PDF" && git push -q || echo "gh-pages: PDF unchanged"
cd - >/dev/null
rm -rf "$TMP"
gh release upload v1.0 "$PDF" --clobber
echo "View:     https://aacharya-cs.github.io/inequalities/Mastering-Inequalities.pdf"
