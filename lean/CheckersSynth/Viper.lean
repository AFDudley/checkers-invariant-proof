import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant
import CheckersSynth.Types
import CheckersSynth.Strata
import CheckersSynth.CheckersDomain

/-!
# `CheckersSynth.Viper`

Pure functional DAgger student rollout runner directly over
`CheckersCore.Transition.{isLegal, apply}` and `CheckersCore.PolicyExpr.select`.
All checkers-hardcoded VIPER leaf/tree synthesis has been deleted and replaced
by the domain-agnostic `GenericSFE.Compose.synthesizePolicy`.
-/

namespace CheckersSynth

open CheckersCore

/-- Roll out a synthesized student policy from a root board through
`CheckersCore.Transition.apply` (Black uses `lookupPolicy`, White branches up
to 3 legal responses to expose counterplay states). -/
def daggerRolloutFromRoot (lookupPolicy : BoardState → PolicyExpr) (maxPlies : Nat)
    (root : BoardState) : List BoardState :=
  let rec loop : Nat → List BoardState → List BoardState → List BoardState
    | 0, _, visited => visited
    | _, [], visited => visited
    | fuel + 1, frontier, visited =>
        let nexts := frontier.flatMap fun b =>
          if b.turn == .black then
            let pi := lookupPolicy b
            let m := pi.select isLegal b
            if isLegal b m then
              let s1 := apply b m
              if s1.midJump then fullTurnSuccessors s1 else [s1]
            else []
          else
            (fullTurnSuccessors b).take 3
        let fresh := nexts.foldl (fun (acc : List BoardState) nxt =>
          if visited.contains nxt || acc.contains nxt then acc else nxt :: acc) []
        loop fuel (fresh.take 24) (visited ++ fresh)
  loop maxPlies [root] [root]

def runDaggerRollouts (req : DaggerRolloutRequest) : Array BoardState :=
  let defaultPi := mkFallbackChain allDiagonals
  let lookup (b : BoardState) : PolicyExpr :=
    match findStratumForBoard b with
    | none => defaultPi
    | some st =>
        let lbl := st.label
        match req.policies.find? (fun p => p.1 == lbl) with
        | some (_, pi) => pi
        | none => defaultPi
  let allBoards := req.roots.foldl (fun (acc : List BoardState) r =>
    let rolled := daggerRolloutFromRoot lookup req.maxPlies r
    rolled.foldl (fun a b => if a.contains b then a else b :: a) acc) []
  allBoards.toArray

end CheckersSynth
