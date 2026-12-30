#!/bin/bash
#
# Works from a clean shell. Everything is `--offline`; nothing here reaches the network, and no
# step touches the mainline workspace (this directory is its own `[workspace]`).
#
#   ./run.sh              build + run
#   ./run.sh --check      build only, no run
#   ./run.sh --evidence   also write the output to ./consumer-run.txt
#
# Exit status is the consumer's own, so a failed assertion fails this script.
set -uo pipefail
cd "$(dirname "$0")" || exit 1

# --- pinned toolchain -------------------------------------------------------------------------
# `cargo clippy` resolves `clippy-driver` from PATH rather than from RUSTC, so PATH must be pinned
# too or clippy reports a false `E0514` inside dependencies. The version comes from the repository's
# `rust-toolchain.toml`; the install location comes from rustup, not from one developer's home
# directory, so this script runs for anyone who has the pinned toolchain installed.
TOOLCHAIN_VERSION="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' ../../rust-toolchain.toml)"
if [ -n "$TOOLCHAIN_VERSION" ]; then
    TOOLCHAIN="$(rustup which --toolchain "$TOOLCHAIN_VERSION" rustc 2>/dev/null || true)"
    if [ -n "$TOOLCHAIN" ]; then
        TOOLCHAIN="$(dirname "$TOOLCHAIN")"
        export PATH="$TOOLCHAIN:$PATH"
        export RUSTC="$TOOLCHAIN/rustc"
        export RUSTDOC="$TOOLCHAIN/rustdoc"
    else
        echo "note: rustup has no $TOOLCHAIN_VERSION toolchain; using the default toolchain" >&2
    fi
fi
CARGO="${TOOLCHAIN:+$TOOLCHAIN/cargo}"
CARGO="${CARGO:-cargo}"

# Keep the build cache small: the host root filesystem is nearly full.
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_BUILD_RUSTC_WRAPPER=

MODE="${1:-run}"
EVIDENCE=0
[ "$MODE" = "--evidence" ] && EVIDENCE=1 && MODE=run

echo "=== 1. the C dependency is absent from this graph ==="
# `cargo tree -i X` exits 101 with "did not match any packages" when X is not in the graph. That
# non-zero status IS the assertion; it is inverted deliberately so a reintroduced `rusqlite` fails
# this script instead of passing it.
#
# The output is captured first rather than piped straight into `grep`, because `set -o pipefail`
# above makes a `cargo tree | grep` pipeline report cargo's 101 even when grep matched — which
# would invert this check and report FAIL on a correct graph. Learned by running it (see
TREE=$("$CARGO" tree --offline -i libsqlite3-sys 2>&1)
TREE_STATUS=$?
if [ $TREE_STATUS -ne 0 ] && printf '%s' "$TREE" | grep -q 'did not match any packages'; then
    echo "PASS: libsqlite3-sys is not in the dependency graph"
else
    echo "FAIL: libsqlite3-sys resolved — the study feature leaked into a model-only consumer"
    printf '%s\n' "$TREE"
    exit 1
fi
# Belt and braces: no `-sys` crate of any kind, which is what "no C toolchain" actually means.
SYS=$("$CARGO" tree --offline 2>/dev/null | grep -E '[a-z0-9_-]+-sys v' | sort -u)
if [ -n "$SYS" ]; then
    echo "FAIL: a -sys crate is in the graph:"
    printf '%s\n' "$SYS"
    exit 1
fi
echo "PASS: no -sys crate anywhere in the graph (no C toolchain required)"

echo
echo "=== 2. it depends on paramend, not on a copy of its source ==="
# A consumer that reached into `crates/` with `#[path]`/`include!` would be recompiling the library
# rather than using it, and would not prove anything about the public API.
#
# The grep strips comments and string-literal text first. This crate's own header and its own
# printed output mention these forms ("no `#[path]`"), so a naive search matches its own
# documentation and reports a violation on a correct tree. A guard that cries wolf is worse than no
# guard, so the pattern below requires the real *attribute* or *macro call* forms:
#   - `#[path = "…"]`  — an attribute, i.e. `#[path` followed by `=`
#   - `include!(…)`, `include_str!(…)`, `include_bytes!(…)` — a macro invocation, i.e. followed by `(`
VIOLATIONS=$(find src -name '*.rs' -print0 2>/dev/null \
    | xargs -0 -r sed -e 's://.*::' -e 's:^[[:space:]]*\*.*::' \
    | grep -nE '#\[path[[:space:]]*=|include(_str|_bytes)?!\(')
if [ -n "$VIOLATIONS" ]; then
    echo "FAIL: a private source include was found in src/:"
    echo "$VIOLATIONS"
    exit 1
fi
if grep -rqE '(\.\./)+crates/' src/ 2>/dev/null; then
    echo "FAIL: a relative path into the library source tree was found in src/"
    exit 1
fi
echo "PASS: no #[path], include!, include_str!, include_bytes! or relative path into crates/"

echo
echo "=== 3. build ==="
if ! "$CARGO" build --offline; then
    echo "FAIL: build"
    exit 1
fi
echo "PASS: built"

if [ "$MODE" = "--check" ]; then
    echo "PASS: --check requested, not running"
    exit 0
fi

echo
echo "=== 4. run ==="
OUT=$(mktemp)
"$CARGO" run --offline --quiet 2>&1 | tee "$OUT"
STATUS=${PIPESTATUS[0]}
echo
if [ $STATUS -ne 0 ]; then
    echo "FAIL: the consumer exited $STATUS"
    rm -f "$OUT"
    exit $STATUS
fi
echo "PASS: the consumer exited 0 with every assertion satisfied"

if [ $EVIDENCE -eq 1 ]; then
    DEST=consumer-run.txt
    cp "$OUT" "$DEST"
    echo "run output written to $DEST"
fi
rm -f "$OUT"
exit 0
