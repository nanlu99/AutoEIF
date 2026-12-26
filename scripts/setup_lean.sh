#!/usr/bin/env bash
# Build AutoEIF's pinned Lean environment into a prefix you own.
#
#   bash scripts/setup_lean.sh PREFIX
#
# Into PREFIX (created if missing; no sudo, nothing written outside it except
# when an existing `elan` on PATH is reused, which installs the toolchain into
# that elan's own home, and except the files Mathlib downloads, 0.4 GB, which it
# keeps in ~/.cache/mathlib or in MATHLIB_CACHE_DIR if set) this script
#
#   1. installs elan (pinned release, checksum verified) unless one is on PATH,
#      and the exact toolchain leanprover/lean4:v4.29.1, checking its version,
#      commit and the sha256 of the `lean` binary (pinned for x86_64 Linux and
#      for macOS on Apple silicon and Intel);
#   2. clones StatLean and checks out commit 0e16c01ad98b..., verifying the SHA,
#      a clean tree, its `lean-toolchain` and the sha256 of its `lake-manifest.json`;
#   3. fetches every Lake dependency at the revision that manifest pins
#      (Mathlib 5e932f97dd25...), then downloads prebuilt Mathlib oleans with
#      `lake exe cache get`, falling back to building from source;
#   4. builds only the StatLean/Mathlib modules AutoEIF imports (derived from
#      src/autoeif/formal, lean/proofs and lean/statlean_ext);
#   5. writes PREFIX/autoeif-lean-manifest.json and PREFIX/oleans.sha256, and
#      PREFIX/env.sh with the `export AUTOEIF_*` lines it also prints. The
#      StatLean oleans it built from the pinned source are the pin-built root
#      (AUTOEIF_LEAN_LOCAL_BUILD).
#
# Idempotent: rerunning verifies what exists and redoes only what is missing.
# Lake runs only inside PREFIX/Stat-Lean, a checkout this script created (it
# refuses any tree without its ownership marker), never against a shared tree.
#
# Options (environment):
#   AUTOEIF_SETUP_NO_CACHE=1   skip `lake exe cache get`; build Mathlib from source
#                              (hours, ~16 cores recommended)
set -euo pipefail

# --- pins -------------------------------------------------------------------
TOOLCHAIN="leanprover/lean4:v4.29.1"
LEAN_VERSION="4.29.1"
LEAN_COMMIT="f72c35b3f637c8c6571d353742168ab66cc22c00"
LEAN_SHA256_X86_64_LINUX="3e0d0d3d801675359f2d4cf9815bfdb417b20b92fdd9d48b3b14c95bbae28bbf"
LEAN_SHA256_ARM64_MACOS="b48bc5ab229bd8b320a224b87e20fc428dba6fa8a1c054bd4fa6def846e19997"
LEAN_SHA256_X86_64_MACOS="1304a3dcdec4537a6d39a890a06931699ef3a1fe4db5271e436a1a715efeace3"
STATLEAN_URL="https://github.com/StatLean/Stat-Lean"
STATLEAN_REV="0e16c01ad98bfc76110491598c334ce8aec273ee"
STATLEAN_MANIFEST_SHA256="67c42f035e6953200de4d0e09bfbe05710cd01e7e7259ee738e10196943c3f1c"
MATHLIB_REV="5e932f97dd25535344f80f9dd8da3aab83df0fe6"
ELAN_VERSION="v4.5.0"
ELAN_SHA256_X86_64_LINUX="797beeb1244d07a6887942f85b32b5c03339c5a69adbb24ffa6ca747eb6bd5e4"
ELAN_SHA256_AARCH64_LINUX="bcbd317af7c5b6a14c55cbaa601045f4bd2513ec36ae38cc0764bd894e270695"
ELAN_SHA256_ARM64_MACOS="168e74a381e01c4d6d322f04dc72ab08fec416cbfb3aaa7805f209231f61acf6"
ELAN_SHA256_X86_64_MACOS="bc2d0b6e303237480fe03080469f758748775a3f84d84c979e6ecce0517f425e"
OWNER_MARKER=".autoeif-setup-owned"

usage() { sed -n '2,33p' "$0"; exit 2; }
[ $# -eq 1 ] || usage
case "$1" in -h|--help) usage ;; esac
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$1"
PREFIX="$(cd "$1" && pwd -P)"
SL="$PREFIX/Stat-Lean"
LOG="$PREFIX/setup.log"
T0=$(date +%s)

say() { printf '[setup_lean %s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG"; }
die() { say "ERROR: $*"; exit 1; }
# Linux has `sha256sum`, macOS has `shasum`; both print "<hash>  <file>".
if command -v sha256sum >/dev/null; then SHA256=(sha256sum); else SHA256=(shasum -a 256); fi
for tool in git curl tar python3 "${SHA256[0]}"; do
  command -v "$tool" >/dev/null || die "required tool not found: $tool"
done
sha_of() { "${SHA256[@]}" "$1" | cut -d' ' -f1; }
# The machine. In a terminal under Rosetta, `uname -m` says x86_64 on an Apple
# silicon Mac; the build for Apple silicon is the one to install there.
PLATFORM="$(uname -s)-$(uname -m)"
if [ "$PLATFORM" = Darwin-x86_64 ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
  PLATFORM=Darwin-arm64
fi
# Nothing from the caller may redirect Lean or Git into another tree.
unset LEAN_PATH LEAN_SRC_PATH LEAN_SYSROOT LAKE_HOME ELAN_TOOLCHAIN \
      GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY \
      GIT_ALTERNATE_OBJECT_DIRECTORIES
export GIT_TERMINAL_PROMPT=0
say "prefix $PREFIX"

# --- 1. elan and the toolchain ----------------------------------------------
if [ -x "$PREFIX/elan/bin/elan" ]; then
  export ELAN_HOME="$PREFIX/elan"
  ELAN="$ELAN_HOME/bin/elan"
elif command -v elan >/dev/null; then
  ELAN="$(command -v elan)"
  say "using existing elan: $ELAN"
else
  case "$PLATFORM" in
    Linux-x86_64)  triple=x86_64-unknown-linux-gnu;  want=$ELAN_SHA256_X86_64_LINUX ;;
    Linux-aarch64) triple=aarch64-unknown-linux-gnu; want=$ELAN_SHA256_AARCH64_LINUX ;;
    Darwin-arm64)  triple=aarch64-apple-darwin;      want=$ELAN_SHA256_ARM64_MACOS ;;
    Darwin-x86_64) triple=x86_64-apple-darwin;       want=$ELAN_SHA256_X86_64_MACOS ;;
    *) die "no pinned elan for $PLATFORM; install elan $ELAN_VERSION yourself and rerun" ;;
  esac
  dl="$PREFIX/downloads"; mkdir -p "$dl"
  tgz="$dl/elan-$ELAN_VERSION-$triple.tar.gz"
  say "installing elan $ELAN_VERSION into $PREFIX/elan"
  curl -sSfL --retry 3 -o "$tgz" \
    "https://github.com/leanprover/elan/releases/download/$ELAN_VERSION/elan-$triple.tar.gz"
  [ "$(sha_of "$tgz")" = "$want" ] || die "elan download checksum mismatch"
  tar -xzf "$tgz" -C "$dl"
  export ELAN_HOME="$PREFIX/elan"
  "$dl/elan-init" -y --no-modify-path --default-toolchain none >>"$LOG" 2>&1
  ELAN="$ELAN_HOME/bin/elan"
fi
say "installing toolchain $TOOLCHAIN"
"$ELAN" toolchain install "$TOOLCHAIN" >>"$LOG" 2>&1 || die "elan toolchain install failed (see $LOG)"
TC="$("$ELAN" run "$TOOLCHAIN" lean --print-prefix)"
LEAN_BIN="$TC/bin"
version="$("$LEAN_BIN/lean" --version)"
case "$version" in
  *"version $LEAN_VERSION,"*"commit $LEAN_COMMIT"*) ;;
  *) die "unexpected toolchain: $version" ;;
esac
lean_sha="$(sha_of "$LEAN_BIN/lean")"
case "$PLATFORM" in
  Linux-x86_64) pinned="$LEAN_SHA256_X86_64_LINUX" ;;
  Darwin-*)     pinned="$LEAN_SHA256_ARM64_MACOS $LEAN_SHA256_X86_64_MACOS" ;;  # an elan already here may hold either
  *)            pinned="$lean_sha" ;;                                          # no pin for this platform
esac
case " $pinned " in *" $lean_sha "*) ;; *) die "lean binary sha256 $lean_sha != pinned" ;; esac
say "toolchain OK: $version"
# Use the toolchain's own lean/lake directly, never an elan proxy.
export PATH="$LEAN_BIN:$PATH"

# --- 2. StatLean at the exact commit ----------------------------------------
if [ ! -e "$SL" ]; then
  say "cloning StatLean"
  git clone -q --no-checkout "$STATLEAN_URL" "$SL"
  touch "$SL/.git/$OWNER_MARKER"
  git -C "$SL" checkout -q --detach "$STATLEAN_REV"
fi
[ -f "$SL/.git/$OWNER_MARKER" ] || die "$SL was not created by this script; refusing to run lake in it"
head="$(git -C "$SL" rev-parse HEAD)"
[ "$head" = "$STATLEAN_REV" ] || die "StatLean HEAD $head != pinned $STATLEAN_REV"
[ -z "$(git -C "$SL" status --porcelain --untracked-files=no)" ] || die "StatLean checkout has local modifications"
[ "$(tr -d '[:space:]' < "$SL/lean-toolchain")" = "$TOOLCHAIN" ] || die "StatLean lean-toolchain differs from $TOOLCHAIN"
[ "$(sha_of "$SL/lake-manifest.json")" = "$STATLEAN_MANIFEST_SHA256" ] \
  || die "StatLean lake-manifest.json differs from the pinned manifest"
say "StatLean OK at $STATLEAN_REV"

# --- 3. Lake dependencies at the manifest's revisions -----------------------
# Shallow, exact-revision fetches (with the remote URL Lake expects, so Lake
# accepts them instead of re-cloning). ProofWidgets also gets its release tag,
# which its build uses to download the prebuilt widget JavaScript.
python3 -I - "$SL/lake-manifest.json" "$MATHLIB_REV" > "$PREFIX/packages.tsv" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1]))
revs = {p["name"]: p for p in manifest["packages"]}
if revs["mathlib"]["rev"] != sys.argv[2]:
    sys.exit(f"manifest mathlib rev {revs['mathlib']['rev']} != pinned {sys.argv[2]}")
for p in manifest["packages"]:
    if p["type"] != "git" or p.get("subDir"):
        sys.exit(f"unsupported package entry {p['name']}")
    print(p["name"], p["url"], p["rev"], p.get("inputRev") or "", sep="\t")
PY
mkdir -p "$SL/.lake/packages"
while IFS=$'\t' read -r name url rev input_rev; do
  dir="$SL/.lake/packages/$name"
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse -q --verify HEAD || true)" = "$rev" ]; then
    continue
  fi
  say "fetching $name @ $rev"
  rm -rf "$dir"; mkdir -p "$dir"
  git -C "$dir" init -q
  git -C "$dir" remote add origin "$url"
  git -C "$dir" -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=120 fetch -q --depth=1 origin "$rev"
  if [ "$name" = proofwidgets ] && [ -n "$input_rev" ]; then
    git -C "$dir" fetch -q --depth=1 origin "refs/tags/$input_rev:refs/tags/$input_rev" || true
  fi
  git -C "$dir" checkout -q --detach "$rev"
done < "$PREFIX/packages.tsv"
while IFS=$'\t' read -r name url rev input_rev; do
  [ "$(git -C "$SL/.lake/packages/$name" rev-parse HEAD)" = "$rev" ] || die "$name not at $rev"
done < "$PREFIX/packages.tsv"
say "dependencies OK (mathlib $MATHLIB_REV)"

cd "$SL"
cache_status=skipped
if [ "${AUTOEIF_SETUP_NO_CACHE:-0}" != 1 ]; then
  say "downloading prebuilt Mathlib oleans (lake exe cache get)"
  if lake exe cache get >>"$LOG" 2>&1; then
    cache_status=ok
  else
    # The toolchain's bundled clang needs glibc >= 2.29 to link the native
    # `cache` executable (e.g. RHEL/Rocky 8 ship 2.28). Run the same pinned
    # Cache program in Lean's interpreter instead: build its oleans only, get
    # ProofWidgets' JS from its pinned official release, then `get`.
    say "native cache executable failed; running Mathlib's Cache in the interpreter"
    if lake build Cache >>"$LOG" 2>&1 \
       && lake env lean --run .lake/packages/mathlib/Cache/Main.lean get --skip-proofwidgets >>"$LOG" 2>&1 \
       && lake build proofwidgets:release >>"$LOG" 2>&1 \
       && [ -f .lake/packages/proofwidgets/.lake/build/js/lake.trace ]; then
      cache_status=ok-interpreted
    else
      cache_status=failed
      say "cache get failed (see $LOG); falling back to building from source"
    fi
  fi
  say "mathlib cache: $cache_status"
fi
[ -z "$(git -C "$SL" status --porcelain --untracked-files=no)" ] || die "lake modified the StatLean checkout"
[ "$(sha_of lake-manifest.json)" = "$STATLEAN_MANIFEST_SHA256" ] || die "lake rewrote lake-manifest.json"

# --- 4. build exactly the modules AutoEIF imports ---------------------------
python3 -I - "$REPO" "$SL" > "$PREFIX/roots.txt" <<'PY'
import pathlib, re, sys
repo, sl = map(pathlib.Path, sys.argv[1:3])
pattern = re.compile(r"\b((?:StatLean|Mathlib)(?:\.[A-Z][A-Za-z0-9_]*)+)")
roots = set()
for sub, glob in (("src/autoeif/formal", "*.py"), ("lean/proofs", "*.lean"),
                  ("lean/statlean_ext", "*.lean")):
    for path in (repo / sub).rglob(glob):
        for line in path.read_text(encoding="utf-8").splitlines():
            if "import" in line:
                roots.update(pattern.findall(line))
def exists(module):
    base = sl if module.startswith("StatLean.") else sl / ".lake/packages/mathlib"
    return (base / (module.replace(".", "/") + ".lean")).is_file()
print("\n".join(sorted(m for m in roots if exists(m))))
PY
roots=(); while IFS= read -r m; do roots+=("$m"); done < "$PREFIX/roots.txt"   # macOS ships bash 3.2: no `mapfile`
[ "${#roots[@]}" -gt 0 ] || die "no import roots found under $REPO"
grep -qx 'StatLean.AsymptoticStatistics.Core.EIF' "$PREFIX/roots.txt" || die "import scan missed Core.EIF"
say "building ${#roots[@]} root modules and their closure"
targets=(); for m in "${roots[@]}"; do targets+=("+$m"); done
lake build "${targets[@]}" >>"$LOG" 2>&1 || die "lake build failed (see $LOG)"
[ -z "$(git -C "$SL" status --porcelain --untracked-files=no)" ] || die "lake modified the StatLean checkout"

# --- 4b. compile the StatLean complement (lean/statlean_ext) ------------------
# These modules keep their StatLean module names but are NOT in the pinned
# StatLean checkout, so lake never builds them; proofs that `import` them (for
# example lean/proofs/DiscountedOPE.lean) need their oleans in the local build
# root. They import only StatLean/Mathlib or each other: compile them with plain
# `lean -o`, dependencies first, with the same LEAN_PATH env.sh produces.
say "compiling lean/statlean_ext modules into the local build root"
LB="$SL/.lake/build/lib/lean"
EXT_LP="$LB"
for _pkg in "$SL"/.lake/packages/*/.lake/build/lib/lean; do [ -d "$_pkg" ] && EXT_LP="$EXT_LP:$_pkg"; done
python3 -I - "$REPO/lean/statlean_ext" > "$PREFIX/ext_order.txt" <<'PY'
import pathlib, re, sys
root = pathlib.Path(sys.argv[1])
mods = {".".join(p.relative_to(root).with_suffix("").parts): p for p in root.rglob("*.lean")}
deps = {m: [i for i in re.findall(r"^import\s+(\S+)\s*$", p.read_text(encoding="utf-8"), re.M)
            if i in mods] for m, p in mods.items()}
order, seen = [], set()
def visit(m):
    if m in seen: return
    seen.add(m)
    for d in sorted(deps[m]): visit(d)
    order.append(m)
for m in sorted(mods): visit(m)
print("\n".join(order))
PY
while read -r m; do
  rel="${m//.//}"
  mkdir -p "$(dirname "$LB/$rel")"
  ( cd "$REPO/lean/statlean_ext" && LEAN_PATH="$EXT_LP" lean -o "$LB/$rel.olean" -i "$LB/$rel.ilean" "$rel.lean" ) >>"$LOG" 2>&1 \
    || die "statlean_ext module $m failed to compile (see $LOG)"
done < "$PREFIX/ext_order.txt"
say "statlean_ext: $(grep -c . "$PREFIX/ext_order.txt") modules compiled"

# --- 5. manifest and environment --------------------------------------------
say "hashing built oleans"
( cd "$SL/.lake" && find . -name '*.olean' -type f -print0 | LC_ALL=C sort -z \
    | xargs -0 "${SHA256[@]}" ) > "$PREFIX/oleans.sha256"
python3 -I - "$PREFIX" "$SL" "$LEAN_BIN" "$TOOLCHAIN" "$version" "$lean_sha" \
    "$STATLEAN_URL" "$STATLEAN_REV" "$cache_status" > "$PREFIX/autoeif-lean-manifest.json" <<'PY'
import hashlib, json, pathlib, sys, time
prefix, sl, lean_bin, toolchain, version, lean_sha, url, rev, cache = sys.argv[1:]
prefix, sl = pathlib.Path(prefix), pathlib.Path(sl)
manifest = json.load(open(sl / "lake-manifest.json"))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
oleans = prefix / "oleans.sha256"
statlean_oleans = sorted(l.split()[1] for l in oleans.read_text().splitlines()
                         if l.split()[1].startswith("./build/"))
print(json.dumps({
    "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "toolchain": toolchain, "lean_version": version, "lean_bin": lean_bin,
    "lean_sha256": lean_sha,
    "statlean": {"url": url, "rev": rev,
                 "lake_manifest_sha256": sha(sl / "lake-manifest.json")},
    "mathlib_rev": next(p["rev"] for p in manifest["packages"] if p["name"] == "mathlib"),
    "packages": {p["name"]: p["rev"] for p in manifest["packages"]},
    "mathlib_cache": cache,
    "roots": (prefix / "roots.txt").read_text().split(),
    "statlean_oleans_built": len(statlean_oleans),
    "oleans_total": len(oleans.read_text().splitlines()),
    "oleans_sha256_file_sha256": sha(oleans),
    "compiled_dependencies_authenticated": False,
}, indent=2, sort_keys=True))
PY
# %q: a directory name may hold a space (an external disk, for example).
printf 'export %s=%q\n' AUTOEIF_LEAN_BIN "$LEAN_BIN" AUTOEIF_LEAN_PREBUILT "$SL" AUTOEIF_STATLEAN_SRC "$SL" \
  AUTOEIF_LEAN_LOCAL_BUILD "$SL/.lake/build/lib/lean" > "$PREFIX/env.sh"
say "done in $(( $(date +%s) - T0 ))s; manifest: $PREFIX/autoeif-lean-manifest.json"
echo
echo "# Add to your shell (or: source $PREFIX/env.sh)"
cat "$PREFIX/env.sh"
