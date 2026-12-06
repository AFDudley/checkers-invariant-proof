{
  pkgs,
  n2c,
  pins,
  lean,
  gateSrc,
}:
let
  pythonEnv = pkgs.python312.withPackages (ps: [
    ps.pyyaml
    ps.zstandard
    ps.numpy
  ]);

  baseToolsEnv = pkgs.buildEnv {
    name = "checkers-invariant-proof-base-tools";
    paths = [
      pkgs.bashInteractive
      pkgs.coreutils
      pkgs.gnugrep
      pkgs.gnused
      pkgs.findutils
      pkgs.which
      pkgs.git
      pkgs.cacert
      pkgs.curl
      pkgs.util-linux
      pkgs.shadow
      pkgs.catatonit
      pythonEnv
      pkgs.gcc
      pkgs.zstd
      pkgs.bitwuzla
      pkgs.abc-verifier
      pkgs.cudd
      pkgs.z3
      pins.agy
      pins.omp
    ];
    ignoreCollisions = true;
  };

  baseToolsLayer = n2c.buildLayer {
    copyToRoot = [ baseToolsEnv ];
  };

  leanLayer = n2c.buildLayer {
    copyToRoot = [ lean.leanDispatch ];
    layers = [ baseToolsLayer ];
  };

  nixLdLibs = pkgs.runCommand "checkers-gate-nix-ld-libs" { } ''
    mkdir -p $out/lib
    for d in ${pkgs.glibc}/lib ${pkgs.stdenv.cc.cc.lib}/lib ${pkgs.zlib}/lib ${pkgs.gmp}/lib ${pkgs.libuv}/lib ${pkgs.cudd}/lib; do
      for f in "$d"/*; do
        ln -sf "$f" "$out/lib/$(basename "$f")"
      done
    done
    ln -sf ${pkgs.glibc}/lib/ld-linux-x86-64.so.2 $out/lib/ld.so
  '';

  fhsRoot = pkgs.runCommand "checkers-gate-fhs-root" { } ''
    mkdir -p $out/usr/bin $out/tmp $out/home $out/etc $out/lib64 $out/run/current-system/sw/share/nix-ld
    chmod 1777 $out/tmp
    ln -s ${pkgs.coreutils}/bin/env $out/usr/bin/env
    ln -s ${pkgs.nix-ld}/libexec/nix-ld $out/lib64/ld-linux-x86-64.so.2
    ln -s ${nixLdLibs}/lib $out/run/current-system/sw/share/nix-ld/lib
    cat > $out/etc/passwd <<'P'
root:x:0:0:root:/root:/bin/sh
nobody:x:65534:65534:nobody:/var/empty:/bin/false
P
    cat > $out/etc/group <<'G'
root:x:0:
nogroup:x:65534:
G
    cat > $out/etc/shadow <<'S'
root:!:1::::::
nobody:!:1::::::
S
    chmod 0640 $out/etc/shadow
    cat > $out/etc/gshadow <<'GS'
root:!::
nogroup:!::
GS
    chmod 0640 $out/etc/gshadow
    cat > $out/etc/nsswitch.conf <<'NS'
passwd: files
group: files
shadow: files
hosts: files dns
NS
  '';

  fhsLayer = n2c.buildLayer {
    copyToRoot = [ fhsRoot ];
    layers = [ leanLayer ];
  };

  gateTree = pkgs.runCommand "checkers-gate-tree" { } ''
    mkdir -p $out/gate
    cp -r ${gateSrc}/. $out/gate/
    chmod -R u+w $out/gate
  '';
in
n2c.buildImage {
  name = "localhost/checkers-invariant-proof-gate";
  layers = [
    baseToolsLayer
    leanLayer
    fhsLayer
  ];
  copyToRoot = [ gateTree ];
  config = {
    WorkingDir = "/gate";
    Env = [
      "PATH=/bin"
      "HOME=/tmp"
      "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
      "CUDD_INCLUDE_DIR=${pkgs.cudd}/include"
      "CUDD_LIB_DIR=${pkgs.cudd}/lib"
    ];
  };
}
