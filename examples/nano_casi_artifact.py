"""Print the installed Nano-CASI IEEE NANO 2026 artifact paths."""

from live_casi import nano_casi_artifact_path


def main() -> None:
    artifact = nano_casi_artifact_path()
    print(f"artifact: {artifact}")
    print(f"matrix:   {artifact / 'tables' / 'full_coverage_matrix.csv'}")


if __name__ == "__main__":
    main()
