{ self, ... }:
{
  perSystem =
    { pkgs, ... }:
    let
      treefmt = pkgs.treefmt.withConfig {
        runtimeInputs = [
          pkgs.deadnix
          pkgs.deno
          pkgs.nixfmt-rs
          pkgs.ruff
          pkgs.mypy
        ];
        settings.formatter = {
          deadnix = {
            command = "deadnix";
            options = [ "--edit" ];
            includes = [ "*.nix" ];
          };
          deno = {
            command = "deno";
            options = [ "fmt" ];
            includes = [
              "*.md"
              "*.yaml"
              "*.yml"
            ];
          };
          nixfmt = {
            command = "nixfmt";
            includes = [ "*.nix" ];
          };
          ruff-check = {
            command = "ruff";
            options = [
              "check"
              "--fix"
            ];
            includes = [ "*.py" ];
          };
          ruff-format = {
            command = "ruff";
            options = [ "format" ];
            includes = [ "*.py" ];
          };
          mypy = {
            command = "sh";
            options = [
              "-euc"
              "PYTHONPATH=${pkgs.python3.pkgs.makePythonPath [ pkgs.python3.pkgs.pyte ]} exec mypy ."
            ];
            includes = [ "*.py" ];
          };
        };
      };
    in
    {
      formatter = treefmt;
      checks.treefmt = treefmt.check self;
    };
}
