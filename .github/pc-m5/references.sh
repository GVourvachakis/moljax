#!/usr/bin/env bash
# Read launch-pinned reference archives and verify both layers of checksums.
set -euo pipefail

launch="$1"
root="$2"
study="$3"
mkdir -p "$root/references"
refs="$root/references.json"
printf '{}\n' > "$refs"

record() {
    local name="$1" directory="$2" commit="$3" tmp="$root/references.next.json"
    [[ "$commit" =~ ^[0-9a-f]{40}$ ]]
    (cd "$directory" && sha256sum --strict -c SHA256SUMS)
    jq --arg name "$name" --arg commit "$commit" --arg directory "$directory" \
        '.[$name] = {$commit, $directory}' "$refs" > "$tmp"
    mv "$tmp" "$refs"
}

download() {
    local name="$1" id="$2" commit="$3" expected="$4"
    local directory="$root/references/$name" zip="$root/$name.zip"
    [[ "$id" =~ ^[0-9]+$ && "$expected" =~ ^[0-9a-f]{64}$ ]]
    gh api "repos/$GITHUB_REPOSITORY/actions/artifacts/$id/zip" > "$zip"
    printf '%s  %s\n' "$expected" "$zip" | sha256sum --strict -c -
    mkdir "$directory"
    unzip -q "$zip" -d "$directory"
    record "$name" "$directory" "$commit"
}

pilot=f5f9cee01f625433d291978341772950003451da
download ladder-64-44 17852181901 "$pilot" 766c991c2ae56ee6493fce7601946899e082dea6ddb5b4357f4c871831ca5633
download ladder-128-42 17854383517 "$pilot" 05720bbbb562a2909fa3b05aa6a4c5de911be8055f9a036bfa464988352a553f
if [[ -d "$root/ladder/ladder-64-43" ]]; then
    record ladder-64-43 "$root/ladder/ladder-64-43" "$study"
else
    download ladder-64-43 "$(jq -er '.REFERENCE_43_ARTIFACT_ID' "$launch")" \
        "$(jq -er '.REFERENCE_43_STUDY_COMMIT' "$launch")" "$(jq -er '.REFERENCE_43_SHA256' "$launch")"
fi
