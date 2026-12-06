{
  description = "checkers-invariant-proof: Nix-built commit-boundary gate (Lean 4.35.0 + Python 3.12 + gcc + agy + omp)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/ac62194c3917d5f474c1a844b6fd6da2db95077d";
    nix2container.url = "github:nlewo/nix2container/42d1df94f001a9416ef08be7b305144074aca9d2";
  };

  outputs = { nixpkgs, nix2container, ... }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      n2c = nix2container.packages.${system}.nix2container;
      gateSrc = pkgs.lib.cleanSource ./.;
      pins = import ./nix/pins.nix { inherit pkgs; };
      lean = import ./nix/lean.nix { inherit pkgs; };
      exophialGate = import ./nix/gate.nix {
        inherit pkgs n2c pins lean gateSrc;
      };
    in
    {
      packages.${system} = {
        exophial-gate = exophialGate;
        inherit (lean) lean4350 leanDispatch;
        inherit (pins) agy omp;
      };
    };
}
