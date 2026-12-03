"""Two-card entry point for the Python AllGather + GEMM example."""

from ag_gemm_distributed import main


if __name__ == "__main__":
    main(expected_ranks=2)
