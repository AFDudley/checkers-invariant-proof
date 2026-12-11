import Lean.Data.Json
import CheckersSynth.Types
import CheckersSynth.Emit

/-!
# `CheckersSynth.Main` (`lake exe synth_cli`)

Top-level CLI entry point for pure functional Lean 4 symbolic synthesis:
* `synth_cli --distill <gpu_export.json> <out_distill.json>`
* `synth_cli --dagger-rollout <req.json> <out_boards.json>`
* `synth_cli --eval-check <req.json> <out_eval.json>`
* `synth_cli --self-test`
-/

open CheckersSynth

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--self-test"] =>
      match selfTest with
      | .ok msg =>
          IO.println msg
          pure 0
      | .error e =>
          IO.eprintln s!"synth_cli --self-test failed: {e}"
          pure 1
  | ["--distill", inPath, outPath] =>
      let txt ← IO.FS.readFile inPath
      match Lean.Json.parse txt >>= decodeDistillRequest with
      | .error e =>
          IO.eprintln s!"synth_cli --distill decode error: {e}"
          pure 1
      | .ok req =>
          let outJson := runDistill req
          IO.FS.writeFile outPath (outJson.pretty ++ "\n")
          IO.println s!"synth_cli --distill: wrote {outPath} (41 strata, {req.samples.size} samples)"
          pure 0
  | ["--dagger-rollout", inPath, outPath] =>
      let txt ← IO.FS.readFile inPath
      match Lean.Json.parse txt >>= decodeDaggerRolloutRequest with
      | .error e =>
          IO.eprintln s!"synth_cli --dagger-rollout decode error: {e}"
          pure 1
      | .ok req =>
          let boards := runDaggerRollouts req
          let outJson := Lean.Json.mkObj
            [ ("boards", Lean.Json.arr (boards.map boardStateToJson))
            , ("count", Lean.Json.num boards.size) ]
          IO.FS.writeFile outPath (outJson.pretty ++ "\n")
          IO.println s!"synth_cli --dagger-rollout: wrote {boards.size} boards to {outPath}"
          pure 0
  | ["--check-expressivity"] =>
      IO.println (runExpressivityCheck.pretty)
      pure 0
  | ["--check-expressivity", outPath] =>
      IO.FS.writeFile outPath (runExpressivityCheck.pretty ++ "\n")
      IO.println s!"synth_cli --check-expressivity: wrote {outPath}"
      pure 0
  | ["--eval-check", inPath, outPath] =>
      let txt ← IO.FS.readFile inPath
      match Lean.Json.parse txt >>= decodeEvalCheckRequest with
      | .error e =>
          IO.eprintln s!"synth_cli --eval-check decode error: {e}"
          pure 1
      | .ok req =>
          let outJson := runEvalCheck req
          IO.FS.writeFile outPath (outJson.compress ++ "\n")
          pure 0
  | _ =>
      IO.eprintln "usage: synth_cli (--self-test | --check-expressivity [out.json] | --distill <in.json> <out.json> | --dagger-rollout <in.json> <out.json> | --eval-check <in.json> <out.json>)"
      pure 2
