"""Run the deployed predictive benchmark against local annotated data."""

from argparse import ArgumentParser
from pathlib import Path

from crowdflow_dna.predictive.evaluation import AlignedDetectorInput, run_predictive_benchmark


def main() -> None:
    """Build the benchmark report, with optional explicitly aligned completed jobs."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pair", nargs=3, action="append", default=[], metavar=("SEQUENCE", "FIRST_GT_FRAME", "JOB_JSON"))
    args = parser.parse_args()
    paired = {}
    for sequence, first, path in args.pair:
        if sequence in paired:
            parser.error(f"Duplicate paired sequence {sequence}.")
        if not first.isdecimal() or int(first) < 1:
            parser.error("FIRST_GT_FRAME must be a one-based frame number.")
        paired[sequence] = AlignedDetectorInput(job_path=Path(path), first_gt_frame=int(first))
    result = run_predictive_benchmark(workspace_root=args.workspace, output_path=args.output, detector_inputs=paired)
    print(f"{result.total_evaluation_windows} scored windows over {len(result.results)} metric rows.")


if __name__ == "__main__":
    main()
