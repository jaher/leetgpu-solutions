#!/bin/bash
# Install the roofline staleness post-commit hook (idempotent).
set -e
root=$(git rev-parse --show-toplevel)
install -m 755 "$root/tools/roofline/post-commit" "$root/.git/hooks/post-commit"
echo "installed $root/.git/hooks/post-commit"
