#!/usr/bin/env bash
# Entry points for the authorised Stage 1 workflow. The launch record is separate
# from the study commit so its SHA can be pinned without a self-reference.
set -euo pipefail

root="$RUNNER_TEMP/pc-c1"
launch="$root/launch.json"
plan="$root/plan.json"
results=benchmarks/results/pc_c1/stage1
experiment=experiment/pc-c1-online-controller

check_sha() {
    [[ "$1" =~ ^[0-9a-f]{40}$ ]]
}

check_digest() {
    [[ "$1" =~ ^[0-9a-f]{64}$ ]]
}

prepare() {
    mkdir -p "$root" "$root/output"
    git show "$GITHUB_SHA:.github/pc-c1-stage1/launch.json" > "$launch"
    wave=$(jq -er '.wave | select(. == "1a" or . == "1b")' "$launch")
    study=$(jq -er '.STUDY_COMMIT' "$launch")
    digest=$(jq -er '.PLAN_SHA256' "$launch")
    check_sha "$study"
    check_digest "$digest"
    stage0_b=$(jq -er '.STAGE0_B_ARTIFACT_RUN // 50727216354 | tostring' "$launch")
    stage0_l4=$(jq -er '.STAGE0_L4_ARTIFACT_RUN // 50797057691 | tostring' "$launch")
    [[ "$stage0_b" =~ ^[0-9]+$ && "$stage0_l4" =~ ^[0-9]+$ ]]
    printf '%s\n' "PC_C1_STAGE0_B_RUN=$stage0_b" "PC_C1_STAGE0_L4_RUN=$stage0_l4" >> "$GITHUB_ENV"
    expected="$study"
    git fetch --no-tags --depth=1 origin "$study"
    test "$(git rev-parse FETCH_HEAD)" = "$study"
    git switch --detach "$study"

    if [[ "$wave" == 1a ]]; then
        cp .github/pc-c1-stage1/pilot.json "$plan"
    else
        pilot_commit=$(jq -er '.PILOT_COMMIT' "$launch")
        pilot_study=$(jq -er '.PILOT_STUDY_COMMIT' "$launch")
        pilot_manifest=$(jq -er '.PILOT_MANIFEST_SHA256' "$launch")
        check_sha "$pilot_commit"
        check_sha "$pilot_study"
        check_digest "$pilot_manifest"
        test "$pilot_study" = f5f9cee01f625433d291978341772950003451da
        git fetch --no-tags --depth=1 origin "$pilot_study"
        test "$(git rev-parse FETCH_HEAD)" = "$pilot_study"
        git diff --exit-code "$pilot_study" "$study" -- moljax benchmarks/__init__.py \
            benchmarks/pc_c1_{a3,fidelity,hook_check,hooks,observer,problem,reference,run}.py \
            benchmarks/pc_c1_stage1_{artifact,job,run,estimator}.py
        git diff "$pilot_study" "$study" -- benchmarks/pc_c1_stage1_plan.py
        git fetch --no-tags --depth=1 origin "$pilot_commit"
        test "$(git rev-parse FETCH_HEAD)" = "$pilot_commit"
        mkdir -p "$root/pilot"
        pilot_files=("$results/pilot.json" "$results/accuracy.json" "$results/accuracy_r2.json"
                     "$results/reference_r2.json" "$results/STAGE1_TABLES.md" "$results/status.json"
                     "$results/SHA256SUMS" "$results/manifests")
        if jq -e '.estimator == true' .github/pc-c1-stage1/pilot.json >/dev/null; then
            pilot_files+=("$results/estimator_arm.json" "$results/step_ratio.json" "$results/realizations.json")
        fi
        git archive "$pilot_commit" -- "${pilot_files[@]}" |
            tar -xf - -C "$root/pilot" --strip-components=4
        printf '%s  %s\n' "$pilot_manifest" "$root/pilot/SHA256SUMS" | sha256sum --strict -c -
        (cd "$root/pilot" && sha256sum --strict -c SHA256SUMS)
        jq -e --arg study "$pilot_study" '.study_commit == $study and .all_gates_passed and .stage1b_projection.fits' \
            "$root/pilot/pilot.json" >/dev/null
        cp .github/pc-c1-stage1/1b.json "$plan"
        printf '%s\n' "PILOT_MANIFEST_SHA256=$pilot_manifest" "PILOT_STUDY_COMMIT=$pilot_study" >> "$GITHUB_ENV"
    fi
    printf '%s  %s\n' "$digest" "$plan" | sha256sum --strict -c -
    printf '%s\n' "PC_C1_WAVE=$wave" "STUDY_COMMIT=$study" "PLAN_SHA256=$digest" \
        "PC_C1_EXPECTED_HEAD=$expected" >> "$GITHUB_ENV"
}

plan_jobs() {
    git fetch --no-tags --depth=1 origin "$experiment"
    test "$(git rev-parse FETCH_HEAD)" = "$PC_C1_EXPECTED_HEAD"
    local planner_flags=()
    if jq -e '.estimator == true' .github/pc-c1-stage1/pilot.json >/dev/null; then
        planner_flags+=(--estimator)
    fi
    python3 -m benchmarks.pc_c1_stage1_plan "$root/recomputed.json" "${planner_flags[@]}"
    cmp .github/pc-c1-stage1/pilot.json "$root/recomputed.json"
    if [[ "$PC_C1_WAVE" == 1b ]]; then
        python3 -m benchmarks.pc_c1_stage1_plan "$root/recomputed-1b.json" --pilot "$root/pilot"
        cmp "$plan" "$root/recomputed-1b.json"
    fi
    emit() {
        local label="$1"
        local query="$2"
        local has_matrix="${3:-}"
        local matrix
        matrix=$(jq -c "$query" "$plan")
        printf '%s=%s\n' "$label" "$matrix" >> "$GITHUB_OUTPUT"
        if [[ "$has_matrix" == matrix ]]; then
            printf 'has_%s=%s\n' "$label" "$(jq -r '.include | length > 0' <<< "$matrix")" >> "$GITHUB_OUTPUT"
        fi
    }
    emit t6442 '{include: [.jobs[] | select(.cell.problem == null and .cell.size == 64 and .cell.seed == 42) | {id}]}' matrix
    emit t6443 '{include: [.jobs[] | select(.cell.size == 64 and .cell.seed == 43) | {id}]}' matrix
    emit t6444 '{include: [.jobs[] | select(.cell.size == 64 and .cell.seed == 44) | {id}]}' matrix
    emit t12842 '{include: [.jobs[] | select(.cell.size == 128 and .cell.seed == 42) | {id}]}' matrix
    emit controls '{include: [.jobs[] | select(.cell.problem != null) | {id}]}'
    emit control_refs '{include: [.reference_jobs[] | select(.problem != null) | {id}]}'
    emit seed42 'any(.reference_jobs[]; .id == "ladder-64-42")'
    emit seed44 'any(.reference_jobs[]; .id == "ladder-64-44")'
    printf 'wave=%s\n' "$PC_C1_WAVE" >> "$GITHUB_OUTPUT"
}

seal() {
    mkdir -p "$root/output"
    (
        cd "$root/output"
        find . -type f ! -path './SHA256SUMS' -printf '%P\0' | sort -z | xargs -0r sha256sum
    ) > "$root/output/SHA256SUMS"
}

publish() {
    local incoming
    incoming=$(find "$root/incoming" -mindepth 1 -maxdepth 1 -type d -name 'combine-a*' -printf '%f\n' |
        sort -V | tail -1)
    test -n "$incoming"
    incoming="$root/incoming/$incoming"
    (cd "$incoming" && sha256sum --strict -c SHA256SUMS)
    jq -e --arg digest "$PLAN_SHA256" '.publishable == true and .plan_sha == $digest' "$incoming/status.json"
    result=$(jq -er '.status' "$incoming/status.json")
    if [[ "$result" == complete ]]; then
        test "$DEPENDENCY_RESULT" = success
    else
        [[ "$PC_C1_WAVE" == 1a && "$result" =~ ^(STOP|HOLD)$ ]]
    fi

    git fetch --no-tags --depth=1 origin "$experiment"
    test "$(git rev-parse FETCH_HEAD)" = "$PC_C1_EXPECTED_HEAD"
    git switch --detach FETCH_HEAD
    if [[ "$PC_C1_WAVE" == 1a ]]; then
        files=(pilot.json accuracy.json accuracy_r2.json reference_r2.json STAGE1_TABLES.md status.json SHA256SUMS manifests)
        message='bench: record the PC-C1 Stage 1a pilot and analysis'
    else
        results="$results/1b"
        files=(stage1b.json accuracy.json accuracy_r2.json reference_r2.json controls.json controls_verdict.json
               cap_vs_memory.json step_setting_comparison.json STAGE1_TABLES.md status.json SHA256SUMS manifests)
        message='bench: record the PC-C1 Stage 1b and analysis'
    fi
    if jq -e '.estimator == true' "$plan" >/dev/null; then
        files+=(estimator_arm.json step_ratio.json realizations.json)
    fi
    mkdir -p "$results"
    for file in "${files[@]}"; do
        test ! -e "$results/$file"
        cp -R "$incoming/$file" "$results/$file"
    done
    git add -- "$results"
    git diff --cached --check
    git -c user.name='github-actions[bot]' \
        -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -m "$message"
    git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push origin "HEAD:refs/heads/$experiment"
    git fetch --no-tags origin
    counts=$(git rev-list --left-right --count "HEAD...origin/$experiment")
    read -r behind ahead <<< "$counts"
    test "$behind $ahead" = '0 0'
    printf 'Remote divergence: %s %s\n' "$behind" "$ahead"
    test "$result" = complete
}

job_history() {
    gh api --paginate --slurp \
        "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/jobs?filter=all&per_page=100" \
        > "$root/history.json"
}

retry_count() {
    jq -r --arg label "$1" '
        [.[] | .jobs[] |
         select(.status == "completed" and (.name == $label or (.name | endswith(" / " + $label))))] |
        length' "$root/history.json"
}

check_retry() {
    local prior
    if (( GITHUB_RUN_ATTEMPT == 1 )); then return; fi
    job_history
    prior=$(retry_count "$PC_TASK $PC_KEY")
    if [[ "$PC_TASK" == trajectory ]]; then
        test "$prior" -eq 0
    else
        test "$prior" -lt 2
    fi
}

trajectory() {
    check_retry
    python -u -m benchmarks.pc_c1_stage1_job "$plan" "$PC_KEY" "$root/output" "$PC_C1_JOB_START"
}

reference() {
    check_retry
    shopt -s nullglob
    for archive in "$root/artifacts/$PC_KEY"-a*; do
        (cd "$archive" && sha256sum --strict -c SHA256SUMS)
        if [[ -f "$archive/reference.json" ]] &&
            jq -e '.status == "rhs_identity_failed" or .status == "unstable"' "$archive/reference.json"; then
            cp -R "$archive/." "$root/output/"
            return 1
        fi
    done
    python -u -m benchmarks.pc_c1_stage1_reference "$plan" "$PC_KEY" "$root/output"
}

analyse() {
    local arguments=() exhausted=()
    check_retry
    # Failed or skipped producers remain visible. The analysis verifies the
    # scheduled artifact set and distinguishes scientific stops from holds.
    jq -ce 'with_entries(.value = .value.result)' <<< "$PC_DEPENDENCIES"
    if [[ "$PC_TASK" == point ]]; then arguments+=(--group "$PC_KEY"); fi
    if [[ "$PC_TASK" == precheck ]]; then arguments+=(--stage0 "$root/stage0"); fi
    if [[ "$PC_TASK" == combine && "$PC_C1_WAVE" == 1b ]]; then
        arguments+=(--pilot "$root/pilot" --pilot-plan .github/pc-c1-stage1/pilot.json
                    --pilot-manifest-sha "$PILOT_MANIFEST_SHA256" --pilot-study-commit "$PILOT_STUDY_COMMIT")
    fi
    if (( GITHUB_RUN_ATTEMPT > 1 )); then
        while read -r job; do
            if [[ "$(retry_count "reference $job")" -ge 2 ]]; then exhausted+=("$job"); fi
        done < <(jq -r '.reference_jobs[].id' "$plan")
        arguments+=(--exhausted "${exhausted[@]}")
    fi
    python -u -m benchmarks.pc_c1_stage1_wave "$PC_TASK" "$plan" "$root/artifacts" "$root/output" \
        "$STUDY_COMMIT" "${arguments[@]}"
}

case "$1" in
    prepare) prepare ;;
    plan) plan_jobs ;;
    seal) seal ;;
    trajectory) trajectory ;;
    reference) reference ;;
    analyse) analyse ;;
    publish) publish ;;
    *) exit 2 ;;
esac
