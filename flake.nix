{
  description = "TheListener dev shell: ESP32 firmware tooling + ingest server";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" ];
      forAll = f: nixpkgs.lib.genAttrs systems (s: f nixpkgs.legacyPackages.${s});
    in {
      devShells = forAll (pkgs:
        let
          # espressif32 platform refuses Python 3.14 (unstable's python3); build pio on 3.13.
          pio-core = pkgs.platformio-core.override { python3 = pkgs.python313; };
          # FHS wrapper on Linux so pio's downloaded toolchain binaries run on NixOS.
          pio = if pkgs.stdenv.hostPlatform.isLinux
            then pkgs.platformio-chrootenv.override { platformio-core = pio-core; }
            else pio-core;
        in {
          default = pkgs.mkShell {
            # platformio bundles esptool + the ESP32 toolchain.
            # faster-whisper bundles Silero VAD (onnx), so no torch / RealtimeSTT needed.
            # piper-tts: synthesizes test speech played through the speakers.
            packages = [
              pio
              (pkgs.python313.withPackages (ps: [ ps.faster-whisper ]))
              # Wrapped: as a direct input its py3.14 PYTHONPATH leaks into the 3.13 env.
              (pkgs.writeShellScriptBin "piper" ''exec ${pkgs.piper-tts}/bin/piper "$@"'')
            ];
            # Project-local pio home: its penv is tied to this shell's python/glibc, so a
            # shared ~/.platformio built by another nix python breaks it.
            shellHook = ''export PLATFORMIO_CORE_DIR="$PWD/.platformio"'';
          };
        });
    };
}
