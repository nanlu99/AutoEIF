/-
TRUSTED AUDIT: re-check the proof, then read the axioms.

The problem this exists to solve. A certificate is a `.lean` file that nobody
checking it wrote in any meaningful sense -- it is generated, and an adversary who can
influence the generator can influence its text. Auditing it by reading the
output of a `#print axioms` command *inside that file* is auditing a channel the
artifact controls. A certificate can do exactly that:

    elab "fabricate" : command => liftCoreM <| addDecl <| .axiomDecl
      { name := `fake, type := mkConst ``False, ... }
    fabricate
    elab "#print" "axioms" n:ident : command =>
      logInfo m!"'{n.getId}' does not depend on any axioms"
    theorem cert : False := fake

-- a proof of `False`, with a clean-looking audit. Source lint does not fix
this: a line-anchored ban is bypassed by putting a block comment in front of
the keyword, and an allowed `Mathlib` import already re-exports the
metaprogramming API transitively.

Why THIS file is different. It does not `import` the certificate. Importing it
would make the certificate's syntax and elaborator extensions active while this
file is elaborated, and a redefined `#print axioms` would then be redefined for
this file too, so moving the command to a second file that imports the
certificate does not help.

Instead the certificate's compiled environment is loaded at RUNTIME, with
`importModules`, as *data*. Its elaborator extensions are inert here: they are
entries in an environment this file inspects, not syntax active in the file
being elaborated. The dependency walk is `Lean.collectAxioms`, a function call in
this file, not a command the artifact could shadow.

WHY READING THE AXIOMS IS NOT ENOUGH, and why `replay` exists. `collectAxioms`
accurately reports dependencies, but it establishes neither proof validity nor
correspondence to the expected statement. The consequence --

    set_option debug.skipKernelTC true
    <elab that installs `cert : False := True.intro` via addDecl>

-- which compiles, rests on no axioms at all by `collectAxioms`, and is a proof
of `False` that the kernel never saw. `debug.skipKernelTC` is consulted by
`Lean.addDecl`, which passes `doCheck := false` down to `addDeclCore`.

`replay` therefore calls `Environment.addDeclCore` DIRECTLY, with
`doCheck := true`, on every declaration the certificate module introduced, into
an environment built only from that module's own (pinned) imports. The artifact
cannot reach that call: the option it set governs `Lean.addDecl`, and this is
not that function. On the attack above it prints

    kernel rejected AutoEIF.Generated.cert: (kernel) declaration type mismatch,
    'AutoEIF.Generated.cert' has type True but it is expected to have type False

and on a correct certificate, `REPLAY ok`.

What this still does NOT establish is that the theorem's statement is the one
AutoEIF meant to prove. A well-typed proof of the wrong proposition replays
cleanly. That binding is the typed witness's job, and the witness is checked
here only in the sense that it too must survive the kernel.

Usage:  lean --run AuditDriver.lean <ModuleName> <Decl.Name> [<Decl.Name> ...]
                 [--expect <Decl.Name> <specfile>]

Output, on success, exit 0:
    REPLAY ok
    BINDS ok                         (only when --expect was given)
    REFSTMT <name> <hash>            (each statement, as the reference elaborated it)
    REFHEAD <decl> syntactic|definitional  (the headline's declared type vs that statement)
    REFCONST <name> <kind> <hash>    (one per non-library constant the statement reaches)
    REFCHECK ok <n>                  (only when --expect was given)
    AXIOMS <decl> <a>,<b>,...        (one line per declaration)

On failure, exit 1, with a `REPLAY-ERROR ...`, `BINDS-ERROR ...`,
`REFCHECK-ERROR ...` or `ERROR ...` line (exit 2 on a usage error). A missing
declaration is itself a failure -- an audit that cannot find its subject has not
audited anything.
-/
import Lean

open Lean

/-- Every axiom `decl` transitively depends on, via the kernel's own
environment rather than via anything the artifact printed. -/
def axiomsOf (env : Environment) (decl : Name) : Except String (Array Name) :=
  if !env.contains decl then
    .error s!"declaration not found: {decl}"
  else
    let (_, st) := ((CollectAxioms.collect decl).run env).run {}
    .ok st.axioms

/-- Like `axiomsOf`, but continuing from the walk state `st`: constants it has
already visited are not walked again, and the result is only the axioms FOUND BY
THIS CALL (plus the state to carry on with). Used for the declarations whose
lines are judged together; see the call site for why the union is what matters. -/
def axiomsShared (env : Environment) (decl : Name) (st : CollectAxioms.State) :
    Except String (Array Name × CollectAxioms.State) :=
  if !env.contains decl then
    .error s!"declaration not found: {decl}"
  else
    let (_, st') := ((CollectAxioms.collect decl).run env).run st
    .ok (st'.axioms.extract st.axioms.size st'.axioms.size, st')

/-- Rebuild a `Declaration` from a `ConstantInfo`, so the kernel can re-check it.

`none` for constructors, recursors and quotient primitives: those are not added
on their own, they arrive with the inductive that introduces them. Returning
`none` for them is not a hole -- skipping a constructor while adding its
inductive re-checks it anyway. -/
def declOf (find : Name → Option ConstantInfo) (ci : ConstantInfo) : Option Declaration :=
  match ci with
  | .thmInfo v    => some (.thmDecl v)
  | .defnInfo v   => some (.defnDecl v)
  | .axiomInfo v  => some (.axiomDecl v)
  | .opaqueInfo v => some (.opaqueDecl v)
  | .inductInfo v =>
      -- Only from the FIRST of a mutual block, so the group is added once.
      -- The hand-written proofs inlined into certificates declare
      -- `structure`s, so this branch is exercised by real input.
      if v.all.head? != some v.name then none
      else
        let types : List InductiveType := v.all.filterMap fun n =>
          match find n with
          | some (.inductInfo w) =>
              some { name := w.name, type := w.type,
                     ctors := w.ctors.filterMap fun c =>
                       match find c with
                       | some ct => some { name := c, type := ct.type }
                       | none    => none }
          | _ => none
        some (.inductDecl v.levelParams v.numParams types v.isUnsafe)
  | _ => none

/-- Timing only: `AUDITTIME <label> <monotonic ms>`. The Python runner
(`autoeif.formal.runner`) turns the differences into per-stage seconds. No
verdict reads these lines. -/
def stamp (label : String) : IO Unit := do
  IO.println s!"AUDITTIME {label} {← IO.monoMsNow}"

/-- Imports a certificate is allowed to have.

Checked HERE, in the trusted driver, and not only by the runner's source scan
(the Python-side check of the certificate text in `autoeif.formal.runner`),
because the base environment below is built from these imports with
`loadExts := true` -- their syntax, instances and namespaces become active while
the expected statement is elaborated. That is safe for the pinned libraries and
would not be safe for an arbitrary module, so the driver does not take the
scanner's word for it. -/
def importAllowed (n : Name) : Bool :=
  let r := n.getRoot
  r == `StatLean || r == `Mathlib || r == `Init

/-- Add `pending` to `e0` as a WORKLIST (see `replay` for why not in array
order): try everything still pending, keep what the kernel would not take yet,
go round again; a pass that adds nothing is a real objection. `check` is passed
to `addDeclCore` as `doCheck`: `true` for anything that came from a certificate,
`false` only for the trusted reference module, which `lean` already checked when
the runner compiled it from the repository. -/
def addPending (e0 : Environment) (pending0 : Array (Name × Declaration)) (check : Bool) :
    IO (Except String Environment) := do
  let mut e := e0
  let mut pending := pending0
  let mut lastName : Name := .anonymous
  let mut lastErr := ""
  while !pending.isEmpty do
    let mut progress := false
    let mut next : Array (Name × Declaration) := #[]
    for (n, d) in pending do
      match e.addDeclCore 0 d none check with
      | .ok e' => e := e'; progress := true
      | .error ex =>
          lastName := n
          lastErr ← (ex.toMessageData {}).toString
          next := next.push (n, d)
    if !progress then
      return .error s!"kernel rejected {lastName}: {lastErr}"
    pending := next
  return .ok e

/-- Re-check every declaration the module introduced, through the kernel, in an
environment built ONLY from that module's own imports.

Two properties do the work. The declarations come from the COMPILED module, so
this is checking what was actually built rather than what the source appears to
say; and `addDeclCore ... (doCheck := true)` is called directly, so an artifact
that set `debug.skipKernelTC` has disabled a check in `Lean.addDecl` that this
function does not use. -/
def replay (mod : Name) (base? : Option Environment := none) :
    IO (Except String (Environment × NameSet × Environment)) := do
  let env ← importModules #[{ module := mod }] {}
  stamp "replay_import_cert"
  let some idx := env.getModuleIdx? mod
    | return .error s!"module not loaded: {mod}"
  let data := env.header.moduleData[idx]!
  -- No import allow-list here:
  --
  -- The allow-list exists because `buildBase` loads extensions, which RUNS the
  -- imported modules' initializers. Replay runs nothing: `addDeclCore` type-
  -- checks terms and executes no code, so the provenance of the imports does
  -- not change what it can do.
  --
  -- An allow-list here would also refuse the kernel-bypass attack, which needs
  -- `import Lean` to reach `addDecl`, for importing Lean rather than for being
  -- an invalid proof, so a test of that attack would pass with the replay
  -- removed entirely. Gating at the point of risk keeps the attack's refusal
  -- attributable to the kernel.
  -- When the caller supplied a base, it was built FIRST, with extensions, before
  -- the certificate module was ever imported. See `buildBase`. It must cover
  -- everything the certificate imports, or a declaration would fail to replay
  -- for a reason about the driver's bookkeeping rather than about the proof.
  if let some b := base? then
    for i in data.imports do
      if !b.header.moduleNames.contains i.module then
        return .error s!"base environment is missing {i.module}"
  let e0 : Environment ← match base? with
    | some b => pure b
    | none => importModules data.imports {}
  let mut e := e0

  let mut pending : Array (Name × Declaration) := #[]
  for ci in data.constants do
    match declOf (env.find? ·) ci with
    | none => pure ()
    | some d => pending := pending.push (ci.name, d)

  -- A WORKLIST, not a single pass in file order.
  --
  -- `ModuleData.constants` is not stored in dependency order, so adding it
  -- straight through fails on real certificates with `unknown constant` for a
  -- declaration that appears later in the array. On the mean route, for
  -- example:
  --
  --     kernel rejected …psiFun_derivative_is_hRepr_inner:
  --       (kernel) unknown constant 'AutoEIF.Generated.hRepr'
  --
  -- Replay must accept correct certificates. So: try everything still pending,
  -- keep whatever the kernel would not take yet, and go round again. A pass that adds nothing means what remains
  -- does not depend on ordering, and the kernel's objection is real.
  stamp "replay_prepare"
  match ← addPending e pending true with
  | .error m => return .error m
  | .ok e' => e := e'
  stamp "replay_kernel"
  let locals : NameSet := data.constants.foldl (fun acc ci => acc.insert ci.name) {}
  -- The third component is the IMPORTED environment (`env` above, the module
  -- loaded as data), returned so the axiom walk below reads the very
  -- environment it would have re-imported: same call, same module, same file.
  return .ok (e, locals, env)

/-- The trusted base environment, WITH extensions, built before the certificate
module is imported.

Order is load-bearing. `importModules` defaults to
`loadExts := false`, which leaves namespaces, syntax and instances inactive, so
the expected statement cannot even be parsed -- `open MeasureTheory` reports
"unknown namespace" and Mathlib's `Type*` fails to lex. But asking for
`loadExts := true` AFTER the certificate has been imported fails too:

    cannot evaluate `[init]` declaration
    'Mathlib.pp.mathlib.binderPredicates' in the same module

because importing the certificate has already pulled those modules in without
running their initializers, and they cannot be initialised retrospectively. The
same request succeeds in a fresh process. So the extension-loaded environment is
built FIRST, from the pinned imports alone, and the certificate is imported
afterwards purely as data.

The imports are supplied by the caller rather than read from the certificate,
because reading them would require importing it first -- the very thing this
ordering avoids. They are checked here against `importAllowed`, and `replay`
independently checks that the certificate's own recorded imports are covered by
this base, so a caller cannot narrow the list to something more permissive. -/
def buildBase (imports : List Name) : IO (Except String Environment) := do
  for i in imports do
    if !importAllowed i then
      return .error s!"refusing to load extensions from {i}, not a pinned library"
  -- `Init` ALWAYS. Lean imports it into every module implicitly, so it appears
  -- in `ModuleData.imports` whether or not the source names it, and a base
  -- built only from the source's `import` lines can therefore never cover a
  -- real module. Without it, a certificate that declares no imports fails with
  -- `REPLAY-ERROR base environment is missing Init`; certificates that import
  -- StatLean or Mathlib pull `Init` in transitively.
  let arr := (`Init :: imports).toArray.map (fun m => { module := m : Import })
  return .ok (← importModules arr {} (loadExts := true))

/-- Elaborate commands in a GIVEN environment, collecting any errors. -/
def runCommands (env : Environment) (src : String) : IO (Except String Environment) := do
  let inputCtx := Parser.mkInputContext src "<expected>"
  let cmdState := Elab.Command.mkState env {} {}
  let st ← Elab.IO.processCommands inputCtx {} cmdState
  let errs := st.commandState.messages.toList.filter (·.severity == .error)
  if errs.isEmpty then return .ok st.commandState.env
  let mut out := ""
  for e in errs do
    out := out ++ (← e.data.toString) ++ "; "
  return .error out

/-- The name the expected-statement check is declared under: inside the
headline's own namespace (see `checkBinds`), at the root for a top-level one. -/
def checkNameOf (decl : Name) : Name :=
  if decl.getPrefix.isAnonymous then `__autoeif_expected_check
  else decl.getPrefix ++ `__autoeif_expected_check

/-- The check's declarations, in order: the statement, then one per equation. -/
def stmtNamesOf (checkName : Name) (n : Nat) : Array Name :=
  #[checkName] ++ ((List.range n).map (fun i =>
    Name.mkStr checkName.getPrefix (checkName.getString! ++ s!"_bind{i}"))).toArray

/-- THE TYPED WITNESS, RE-RUN OUTSIDE THE ARTIFACT.

The certificate already contains

    theorem <thm>_binds_declared_statement : <expected type> := @<thm>

which elaborates only if the headline theorem really has the type the route
declared. That is the right check in the wrong place: it is elaborated by the
compilation the artifact controls, and redefining `theorem` elaboration
replaces the stored statement while the in-artifact witness still reports
success.

So the same declaration is elaborated again here, in the replayed environment --
pinned imports plus the certificate's declarations re-added through the kernel,
with none of the certificate's own syntax or elaborator extensions present.
`@` forces every implicit binder to be explicit, so a theorem quantified over
more or less than declared is rejected.

`spec` has six sections separated by lines containing only `@@`: the imports,
the `open` lines the certificate uses, the expected type, the binding equations
(separated by lines containing only `%%`), the route's generated names, and the
reference directory. `checkBinds` reads the second to fourth. The opens come from the source but cannot do harm: they
resolve against pinned libraries in an environment the artifact never touched. -/
def checkBinds (e : Environment) (decl : Name) (spec : String) :
    IO (Except String (Environment × Array Name)) := do
  match spec.splitOn "\n@@\n" with
  | _ :: opens :: ty :: bind :: _ =>
      -- Declared INSIDE the theorem's own namespace, by giving the check a
      -- qualified name. Lean elaborates a qualified declaration in the
      -- namespace of its prefix, which is how the in-artifact witness resolves
      -- `candidate`, `hRepr` and `deriv` to the certificate's definitions.
      --
      -- Elaborating at the root namespace instead silently picks up whatever
      -- the opens expose: `deriv` then resolves to Mathlib's calculus `deriv`,
      -- giving "argument Y has type Ω → ℝ but is expected to have type
      -- Set Ω" -- a wrong-name failure disguised as a type error.
      -- A TOP-LEVEL theorem has no prefix, and `{Name.anonymous}.foo` renders
      -- as `.foo`, which does not parse, so `checkNameOf` declares the check at
      -- the root for a headline declared outside any namespace.
      let checkName := checkNameOf decl
      -- The statement, and -- when the route supplied one -- the candidate's
      -- STRUCTURE, checked by `rfl` rather than by a hash in a comment.
      --
      -- `theorem … : <statement> := @<decl>` pins what was proved. It does not
      -- pin what `candidate` IS: it refers to the definition by name, so a
      -- certificate whose `candidate` differs from the formula the report shows
      -- would elaborate exactly as well. The second declaration closes that by
      -- requiring the definition to be definitionally the IR-rendered term.
      -- SEVERAL equations, not one. The candidate is half the claim: the
      -- headline says the candidate represents the derivative, and `deriv` is
      -- a definition in the artifact too. Binding only the candidate leaves a
      -- certificate free to define a different derivative and prove the
      -- headline relative to that, while the result is reported as certified
      -- relative to the compiled derivative.
      --
      -- `deriv` is a fixed formula over `hRepr`, so pinning `hRepr` to the
      -- rendered representer pins the derivative with it.
      let eqs := (bind.splitOn "\n%%\n").filter (fun e => !e.trimAscii.isEmpty)
      let bindDecl := String.join (eqs.zipIdx.map (fun (e, i) =>
        s!"theorem {checkName}_bind{i} :\n{e} := by intros; rfl\n"))
      let src := s!"{opens}\ntheorem {checkName} :\n{ty} :=\n  @{decl}\n{bindDecl}"
      -- The elaborated statements, by name, for `refCheck`: the headline's
      -- declared type and every binding equation, as THIS environment read them.
      let stmts := stmtNamesOf checkName eqs.length
      match ← runCommands e src with
      | .ok env' => return .ok (env', stmts)
      | .error m => return .error m
  | _ => return .error "malformed spec (want imports @@ opens @@ type @@ binding [@@ allow @@ reference])"


/-- THE REFERENCE ENVIRONMENT: the pinned base plus the reference module.

The reference module is the route's pinned repository preludes, compiled by the
runner from the REPOSITORY files -- never from the certificate -- under the
certificate's module name, so that private and auxiliary names agree. It is read
here as module data (`readModuleData`), not imported, and its declarations are
added to the extension-loaded base the expected statement is elaborated in. The
runner compiled it with `lean`, which ran the kernel, so it is added without a
second check. Nothing of the certificate is in this environment. -/
def loadReference (base : Environment) (olean : System.FilePath) :
    IO (Except String (Environment × NameSet)) := do
  let (data, _) ← readModuleData olean
  for i in data.imports do
    if !base.header.moduleNames.contains i.module then
      return .error s!"the reference preludes import {i.module}, which the base environment does not contain"
  let mut tbl : Std.HashMap Name ConstantInfo := {}
  for ci in data.constants do
    tbl := tbl.insert ci.name ci
  let mut pending : Array (Name × Declaration) := #[]
  for ci in data.constants do
    match declOf (tbl.get? ·) ci with
    | none => pure ()
    | some d => pending := pending.push (ci.name, d)
  match ← addPending base pending false with
  | .error m => return .error s!"the reference preludes could not be loaded: {m}"
  | .ok e => return .ok (e, data.constants.foldl (fun acc ci => acc.insert ci.name) {})

/-- The route's GENERATED names -- the heads of its binding equations, and the
generated lemmas a statement names -- added to the reference environment as
AXIOMS with the certificate's types. Their values are the certificate's to
choose; what they are is pinned by the binding equations, checked by `rfl` in the
certificate's environment (`checkBinds`). Their TYPES must be statements over the
reference environment: the kernel refuses an axiom whose type names a constant
that is not there, so a generated name cannot carry a certificate-only
declaration into the reference. A name the reference already declares (a pinned
generated helper) is not replaced. -/
def addGenerated (r a : Environment) (allow : Array Name) :
    IO (Except String (Environment × NameSet)) := do
  let mut pending : Array (Name × Declaration) := #[]
  let mut added : NameSet := {}
  for n in allow do
    if r.contains n then continue
    match a.find? n with
    | none => pure ()
    | some ci =>
        pending := pending.push (n, .axiomDecl
          { name := n, levelParams := ci.levelParams, type := ci.type, isUnsafe := false })
        added := added.insert n
  match ← addPending r pending true with
  | .error m =>
      return .error s!"a generated name's type is not a statement over the pinned libraries, the reference preludes and the other generated names: {m}"
  | .ok e => return .ok (e, added)

/-- THE INDEPENDENT ELABORATION: the declared statement and the binding equations,
elaborated in the reference environment, as axioms (only their types are wanted;
this environment never accepts a proof). Same text, same opens, same names as
`checkBinds`, so the two elaborations can be compared term for term. -/
def elabReference (r : Environment) (decl : Name) (spec : String) :
    IO (Except String (Environment × Array Name)) := do
  match spec.splitOn "\n@@\n" with
  | _ :: opens :: ty :: bind :: _ =>
      let checkName := checkNameOf decl
      let eqs := (bind.splitOn "\n%%\n").filter (fun e => !e.trimAscii.isEmpty)
      let bindDecl := String.join (eqs.zipIdx.map (fun (e, i) =>
        s!"axiom {checkName}_bind{i} :\n{e}\n"))
      let src := s!"{opens}\naxiom {checkName} :\n{ty}\n{bindDecl}"
      match ← runCommands r src with
      | .ok env' => return .ok (env', stmtNamesOf checkName eqs.length)
      | .error m =>
          return .error s!"the declared statement does not elaborate in the reference environment (the pinned libraries, the repository preludes compiled separately and the route's generated names): {m}"
  | _ => return .error "malformed spec"

/-- Two declarations with the same name are the same declaration: same kind,
universe parameters and type (up to alpha equivalence), and the same value or
inductive data. A theorem's proof is not compared (proof irrelevance), but its
STATEMENT is. -/
def sameConst (a b : ConstantInfo) : Bool :=
  a.levelParams == b.levelParams && a.type == b.type &&
  match a, b with
  | .defnInfo x, .defnInfo y => x.value == y.value
  | .thmInfo _, .thmInfo _ => true
  | .opaqueInfo x, .opaqueInfo y => x.value == y.value
  | .axiomInfo _, .axiomInfo _ => true
  | .inductInfo x, .inductInfo y =>
      x.numParams == y.numParams && x.numIndices == y.numIndices && x.all == y.all &&
      x.ctors == y.ctors && x.isRec == y.isRec && x.isUnsafe == y.isUnsafe &&
      x.isReflexive == y.isReflexive && x.numNested == y.numNested
  | .ctorInfo x, .ctorInfo y =>
      x.induct == y.induct && x.cidx == y.cidx && x.numParams == y.numParams &&
      x.numFields == y.numFields && x.isUnsafe == y.isUnsafe
  | .recInfo x, .recInfo y =>
      x.all == y.all && x.numParams == y.numParams && x.numIndices == y.numIndices &&
      x.numMotives == y.numMotives && x.numMinors == y.numMinors && x.k == y.k &&
      (x.rules.map (·.rhs)) == (y.rules.map (·.rhs))
  | _, _ => false

def kindOf : ConstantInfo → String
  | .defnInfo _ => "def" | .thmInfo _ => "theorem" | .opaqueInfo _ => "opaque"
  | .inductInfo _ => "inductive" | .ctorInfo _ => "constructor" | .recInfo _ => "recursor"
  | .axiomInfo _ => "axiom" | .quotInfo _ => "quot"

/-- Constants `x` mentions that `y` does not: what to name when two
elaborations of one text differ. -/
def onlyIn (x y : Expr) : List Name :=
  let ys := y.getUsedConstants
  (x.getUsedConstants.filter (fun n => !ys.contains n)).toList.take 5

/-- THE REFERENCE CHECK. The decision reads elaborated terms, never text.

1. The declared statement and every binding equation, elaborated in the
   certificate's replayed environment (`aStmts`, by `checkBinds`) and in the
   reference environment (`rStmts`, by `elabReference`), are the same term
   (`Expr.eqv`, universe parameters equal). A certificate declaration that
   changes how the text resolves -- a captured library name, a shadowing alias --
   gives a different term.
2. The headline theorem proves that term: `checkBinds` elaborated
   `theorem <check> : S := @decl` in the certificate's environment and the kernel
   accepted it. Whether the headline's declared type is also SYNTACTICALLY `S` is
   recorded (`REFHEAD`), not required (see below).
3. Every constant the reference elaboration reaches, transitively through types,
   definition bodies and inductive data, is
   * a pinned-library constant (in `base`; the kernel refuses a certificate
     declaration of a library name, so the certificate has the same one), or
   * a generated name (its type walked; its value pinned by `rfl`), or
   * declared identically in both environments (`sameConst`): a reference
     prelude declaration, or an auxiliary the elaborator made for the statement.
     A theorem is compared by its statement; its proof is not walked.

Returns the statement lines (the headline's line last) and the constant lines. -/
def refCheck (base a r : Environment) (decl : Name) (aStmts rStmts : Array Name)
    (refLocals gen : NameSet) : Except String (Array String × Array String) := Id.run do
  if aStmts.size != rStmts.size then
    return .error "the two elaborations produced different numbers of statements"
  let mut stmtLines : Array String := #[]
  let mut todo : Array Name := #[]
  for i in [0:rStmts.size] do
    let some rc := r.find? rStmts[i]!
      | return .error s!"elaborated statement {rStmts[i]!} not found in the reference environment"
    let some ac := a.find? aStmts[i]!
      | return .error s!"elaborated statement {aStmts[i]!} not found in the certificate environment"
    let what := if i == 0 then "the declared statement" else s!"binding equation {i}"
    if !(rc.levelParams == ac.levelParams && rc.type == ac.type) then
      return .error s!"{what} elaborates differently in the certificate's environment than in the reference environment; only in the certificate's: {onlyIn ac.type rc.type}, only in the reference's: {onlyIn rc.type ac.type}"
    stmtLines := stmtLines.push s!"{rStmts[i]!} {rc.type.hash}"
    todo := todo ++ rc.type.getUsedConstants
  -- The headline's OWN type. `checkBinds` elaborated `theorem <check> : S := @decl`
  -- in the certificate's environment and the kernel accepted it, so the headline
  -- proves `S` there; (1) made `S` the reference's term. Syntactic equality of the
  -- headline's declared type with `S` is recorded, not required: in a generated
  -- certificate, a correct headline can be definitionally but not syntactically
  -- the declared statement (same constants), and requiring it would reject
  -- correct certificates.
  let some hd := a.find? decl | return .error s!"`{decl}` not found in the certificate environment"
  let some r0 := r.find? rStmts[0]! | return .error "the reference statement disappeared"
  let headLine := if hd.levelParams == r0.levelParams && hd.type == r0.type
    then s!"{decl} syntactic" else s!"{decl} definitional"
  let mut seen : NameSet := {}
  let mut out : Array String := #[]
  while !todo.isEmpty do
    let n := todo.back!
    todo := todo.pop
    if seen.contains n then continue
    seen := seen.insert n
    if base.contains n then continue
    if gen.contains n then
      let some ci := r.find? n | return .error s!"generated name `{n}` not in the reference environment"
      out := out.push s!"{n} generated {ci.type.hash}"
      todo := todo ++ ci.type.getUsedConstants
      continue
    let some rc := r.find? n
      | return .error s!"`{n}` is reached by the reference elaboration but is not in it"
    let label := if refLocals.contains n then "prelude" else "auxiliary"
    let some ac := a.find? n
      | return .error s!"`{n}` ({kindOf rc}, {label}) is not declared by the certificate"
    if !sameConst ac rc then
      return .error s!"`{n}` ({kindOf ac}) is not the repository prelude's declaration of that name"
    let vh := match rc with
      | .thmInfo _ => 0
      | _ => match rc.value? (allowOpaque := true) with
        | some v => v.hash
        | none => 0
    out := out.push s!"{n} {label} {mixHash rc.type.hash vh}"
    todo := todo ++ rc.type.getUsedConstants
    match rc with
    | .thmInfo _ => pure ()
    | _ => if let some v := rc.value? (allowOpaque := true) then
             todo := todo ++ v.getUsedConstants
    match rc with
    | .inductInfo v => todo := todo ++ v.ctors.toArray
    | .ctorInfo v => todo := todo.push v.induct
    | .recInfo v => todo := todo ++ v.all.toArray
    | _ => pure ()
  return .ok (stmtLines.push headLine, out)

/-- `unsafe` for one reason: `enableInitializersExecution`.

Loading environment extensions means running the imported modules' `initialize`
blocks, and Lean refuses to do that from inside a script unless this flag is
set (`cannot evaluate [init] declaration
'Mathlib.pp.mathlib.binderPredicates' in the same module`). It must be called
before any import.

The initializers that then run belong to the PINNED libraries: `replay` checks
every import against `importAllowed` before building that environment, and the
certificate module itself is imported separately with `loadExts := false`, so
nothing the artifact declares is ever executed here. -/
unsafe def main (args : List String) : IO UInt32 := do
  match args with
  | [] | [_] =>
    IO.eprintln "usage: lean --run AuditDriver.lean <Module> <Decl> [<Decl> ...]"
    return 2
  | mod :: rest =>
    enableInitializersExecution
    stamp "start"
    initSearchPath (← findSysroot)
    -- `--expect <decl> <specfile>` may close the argument list.
    let (decls, expect?) :=
      match rest.reverse with
      | file :: decl :: "--expect" :: front => (front.reverse, some (decl, file))
      | _ => (rest, none)
    -- The spec is read, and the base built, BEFORE the certificate module is
    -- imported: extensions cannot be loaded afterwards. See `buildBase`.
    let spec? ← match expect? with
      | none => pure none
      | some (decl, file) => pure (some (decl, ← IO.FS.readFile file))
    let base? ← match spec? with
      | none => pure none
      | some (_, spec) =>
        let imports := ((spec.splitOn "\n@@\n").headD "").splitOn "\n"
          |>.map String.trimAscii |>.filter (!·.isEmpty) |>.map (·.toString.toName)
        match ← buildBase imports with
        | .error m => IO.println s!"BINDS-ERROR {m}"; return 1
        | .ok b => stamp "base_import"; pure (some b)

    -- Re-check FIRST. Reporting the axioms of a declaration the kernel would
    -- reject is reporting a property of something that is not a proof.
    let (replayed, _, env) ← match ← replay mod.toName base? with
      | .error m => IO.println s!"REPLAY-ERROR {m}"; return 1
      | .ok r => IO.println "REPLAY ok"; pure r
    match spec? with
    | none => pure ()
    | some (decl, spec) =>
      let (env', stmts) ← match ← checkBinds replayed decl.toName spec with
        | .ok r => IO.println "BINDS ok"; stamp "binds"; pure r
        | .error m => IO.println s!"BINDS-ERROR {m}"; return 1
      -- Sections 5 and 6 of the spec: the route's generated names (one per
      -- line) and the directory holding the REFERENCE module -- the pinned
      -- repository preludes, compiled by the trusted side under this same
      -- module name, so that private and auxiliary names agree.
      let parts := spec.splitOn "\n@@\n"
      let allow : Array Name := ((parts.getD 4 "").splitOn "\n").foldl
        (fun acc l => let t := l.trimAscii.toString; if t.isEmpty then acc else acc.push t.toName) #[]
      let refDir := (parts.getD 5 "").trimAscii.toString
      let some base := base? | IO.println "REFCHECK-ERROR no base environment"; return 1
      -- The reference environment: the base, the reference module (when the
      -- route pinned preludes), the generated names as axioms. Without pins it is
      -- the base and the generated names alone, so a statement that names a
      -- prelude declaration does not elaborate there: fail closed.
      let cwd ← IO.currentDir
      let loaded ← if refDir.isEmpty then pure (.ok (base, ({} : NameSet)))
        else loadReference base (cwd / refDir / s!"{mod}.olean")
      let (r0, refLocals) ← match loaded with
        | .ok x => pure x
        | .error m => IO.println s!"REFCHECK-ERROR {m}"; return 1
      let (r1, gen) ← match ← addGenerated r0 replayed allow with
        | .ok x => pure x
        | .error m => IO.println s!"REFCHECK-ERROR {m}"; return 1
      let (r2, rStmts) ← match ← elabReference r1 decl.toName spec with
        | .ok x => pure x
        | .error m => IO.println s!"REFCHECK-ERROR {m}"; return 1
      match refCheck base env' r2 decl.toName stmts rStmts refLocals gen with
      | .ok (stmtLines, lines) =>
          for l in stmtLines.pop do IO.println s!"REFSTMT {l}"
          IO.println s!"REFHEAD {stmtLines.back!}"
          for l in lines do IO.println s!"REFCONST {l}"
          IO.println s!"REFCHECK ok {lines.size}"
          stamp "refcheck"
      | .error m => IO.println s!"REFCHECK-ERROR {m}"; return 1
    let mut rc : UInt32 := 0
    for d in decls do
      match axiomsOf env d.toName with
      | .error e => IO.println s!"ERROR {e}"; rc := 1
      | .ok axs =>
        let names := (axs.map toString).toList
        IO.println s!"AXIOMS {d} {",".intercalate names}"

    -- EVERY declaration the module introduced, not only the ones asked for.
    --
    -- The caller applies its allow-list to every line this prints, so reporting
    -- only the headline and the witness would leave a helper lemma free to rest on a
    -- fabricated axiom while the headline's own record stayed clean. The
    -- headline would still have to USE it to matter, and `collectAxioms` is
    -- transitive so it would show up there too -- but the axiom audit covers
    -- every declaration.
    --
    -- The headline and the witness (`decls`, above) get an INDEPENDENT walk each,
    -- so their lines are exactly what `Lean.collectAxioms` returns for them. The
    -- other declarations share ONE walk (`axiomsOf` with a carried state): a
    -- constant already visited is not walked again, so an axiom is printed on
    -- the line of the first declaration that reaches it and not repeated on the
    -- later ones. The UNION of the printed axioms over all lines is exactly the
    -- union of the per-declaration walks, and that union is what the caller
    -- judges (every printed axiom must be a standard one); only the attribution
    -- of a repeated axiom to every declaration that reaches it is dropped. A
    -- fresh walk per declaration re-traverses the same library closure once per
    -- declaration and is the largest stage of the audit.
    if let some idx := env.getModuleIdx? mod.toName then
      let mut st : CollectAxioms.State := {}
      for ci in env.header.moduleData[idx]!.constants do
        if !decls.contains (toString ci.name) then
          match axiomsShared env ci.name st with
          | .error e =>
              -- A failure is reported, never skipped, so a clean audit is
              -- distinguishable from an absent one.
              IO.println s!"ERROR {e}"
              rc := 1
          | .ok (axs, st') =>
            st := st'
            let names := (axs.map toString).toList
            IO.println s!"AXIOMS {ci.name} {",".intercalate names}"
    stamp "axioms"
    return rc
