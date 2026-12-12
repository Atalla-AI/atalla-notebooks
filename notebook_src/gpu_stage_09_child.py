
import sys
import json
import time
import math
import re
import hashlib
import traceback
import importlib.metadata as metadata
from pathlib import Path

csv_path = Path(sys.argv[1])
reference_path = Path(sys.argv[2])
result_path = Path(sys.argv[3])

reference = json.loads(reference_path.read_text())

evidence = {
    "schema": "atalla.rapids-integration/1",
    "status": "NOT_RUN",
    "python": sys.version,
    "sdk_version": reference["sdk_version"],
    "sdk_commit": reference["sdk_commit"],
    "sdk_commit_verified": reference["sdk_commit_verified"],
    "dataset_sha256": reference["dataset_sha256"],
    "gpu": {},
    "packages": {},
    "checks": [],
    "errors": [],
    "scope": (
        "Independent RAPIDS GPU operations on "
        "Atalla's CPU-validated synthetic dataset"
    ),
}

def verify(label, condition, observed=None):
    passed = bool(condition)

    evidence["checks"].append({
        "name": label,
        "passed": passed,
        "observed": observed,
    })

    print(
        "[PASS]" if passed else "[FAIL]",
        label,
        observed if observed is not None else "",
        flush=True,
    )

    return passed


def run_stage(label, operation):
    started = time.perf_counter()

    try:
        operation()
        cp.cuda.runtime.deviceSynchronize()

        print(
            label,
            "completed in",
            round(time.perf_counter() - started, 4),
            "seconds",
            flush=True,
        )

    except Exception as exc:
        evidence["errors"].append({
            "stage": label,
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        })

        verify(
            label + " execution",
            False,
            str(exc),
        )


try:
    import cupy as cp
    import cudf
    import rmm
    import numpy as np

    assert sys.version_info[:2] == (3, 13)

    # ------------------------------------------------
    # 01. Hardware verification
    # ------------------------------------------------

    device = cp.cuda.Device(0)

    with device:
        properties = cp.cuda.runtime.getDeviceProperties(0)

        gpu_name = properties["name"]

        if isinstance(gpu_name, bytes):
            gpu_name = gpu_name.decode()

        free_memory, total_memory = (
            cp.cuda.runtime.memGetInfo()
        )

        evidence["gpu"] = {
            "name": gpu_name,
            "compute_capability": str(
                device.compute_capability
            ),
            "total_memory_gib": round(
                total_memory / 1024**3, 2
            ),
            "free_memory_gib": round(
                free_memory / 1024**3, 2
            ),
            "driver_version": (
                cp.cuda.runtime.driverGetVersion()
            ),
            "runtime_version": (
                cp.cuda.runtime.runtimeGetVersion()
            ),
        }

        print(
            json.dumps(evidence["gpu"], indent=2),
            flush=True,
        )

    verify(
        "NVIDIA CUDA device available",
        cp.cuda.runtime.getDeviceCount() >= 1,
    )

    verify(
        "Blackwell compute capability SM120",
        str(device.compute_capability) == "120",
        str(device.compute_capability),
    )

    verify(
        "Expected RTX PRO 6000 GPU",
        "RTX PRO 6000" in gpu_name.upper(),
        gpu_name,
    )

    verify(
        "Input CSV matches Atalla reference",
        hashlib.sha256(
            csv_path.read_bytes()
        ).hexdigest() == reference["dataset_sha256"],
    )

    for distribution in (
        "cudf-cu13",
        "rmm-cu13",
        "cudf-polars-cu13",
        "dask-cudf-cu13",
        "cuml-cu13",
        "cugraph-cu13",
        "cupy-cuda13x",
        "polars",
        "pyarrow",
        "numpy",
    ):
        try:
            evidence["packages"][distribution] = (
                metadata.version(distribution)
            )
        except metadata.PackageNotFoundError:
            evidence["packages"][distribution] = None

    # ------------------------------------------------
    # 02. Load the actual Atalla dataset with cuDF
    # ------------------------------------------------

    df = cudf.read_csv(
        str(csv_path),
        keep_default_na=False,
        na_values=[""],
    )

    cp.cuda.runtime.deviceSynchronize()

    # ------------------------------------------------
    # 03. cuDF profiling and data quality
    # ------------------------------------------------

    def cudf_validation():

        row_count = len(df)

        duplicate_count = (
            row_count - len(df.drop_duplicates())
        )

        null_messages = int(
            df["customer_message"].isna().sum()
        )

        null_replies = int(
            df["agent_reply"].isna().sum()
        )

        blank_replies = int(
            (
                df["agent_reply"].notna()
                & (
                    df["agent_reply"].fillna("")
                    .str.strip() == ""
                )
            ).sum()
        )

        category_counts = {
            str(k): int(v)
            for k, v in df["category"]
            .value_counts()
            .to_pandas()
            .items()
        }

        verify(
            "cuDF row count equals Atalla SDK",
            row_count == reference["sdk_rows"],
            row_count,
        )

        verify(
            "cuDF exact duplicates equal Atalla SDK",
            duplicate_count == reference["sdk_duplicates"],
            duplicate_count,
        )

        verify(
            "cuDF null customer messages",
            null_messages == reference["null_message"],
            null_messages,
        )

        verify(
            "cuDF null agent replies",
            null_replies == reference["null_reply"],
            null_replies,
        )

        verify(
            "cuDF whitespace-only replies",
            blank_replies == reference["blank_reply"],
            blank_replies,
        )

        verify(
            "cuDF category distribution",
            category_counts == reference["classes"],
            category_counts,
        )

        email_count = 0
        phone_count = 0

        for column in (
            "customer_message",
            "agent_reply",
        ):
            messages = df[column].fillna("")

            email_count += int(
                messages.str.count(
                    r"[\w.+-]+@example\.org"
                ).sum()
            )

            phone_count += int(
                messages.str.count(
                    r"\b\d{3}-\d{3}-\d{4}\b"
                ).sum()
            )

        verify(
            "cuDF fixture email pattern count",
            email_count == reference["emails"],
            email_count,
        )

        verify(
            "cuDF fixture phone pattern count",
            phone_count == reference["phones"],
            phone_count,
        )

    run_stage("cuDF data profiling", cudf_validation)

    # ------------------------------------------------
    # 04. CuPy GPU numerical validation
    # ------------------------------------------------

    def cupy_validation():

        values = cp.asarray(
            df["priority_score"].to_cupy()
        )

        outliers = int(
            cp.count_nonzero(values > 1000).item()
        )

        verify(
            "CuPy injected extreme values",
            outliers == reference["outliers"],
            outliers,
        )

        quantiles = cp.percentile(
            values,
            cp.asarray([25.0, 75.0]),
        )

        q1 = quantiles[0]
        q3 = quantiles[1]
        iqr = q3 - q1

        iqr_outliers = int(
            cp.count_nonzero(
                (values < q1 - 1.5 * iqr)
                | (values > q3 + 1.5 * iqr)
            ).item()
        )

        verify(
            "CuPy IQR outlier detection",
            iqr_outliers == reference["outliers"],
            iqr_outliers,
        )

        verify(
            "CuPy finite numerical mean",
            bool(cp.isfinite(values.mean()).item()),
            float(values.mean().item()),
        )

    run_stage("CuPy numerical analysis", cupy_validation)

    # ------------------------------------------------
    # 05. RMM GPU allocation
    # ------------------------------------------------

    def rmm_validation():

        allocation_size = 16 * 1024 * 1024

        buffer = rmm.DeviceBuffer(
            size=allocation_size
        )

        verify(
            "RMM device allocation",
            buffer.ptr != 0
            and buffer.size == allocation_size,
            {
                "allocated_bytes": buffer.size
            },
        )

        del buffer

    run_stage("RMM memory allocation", rmm_validation)

    # ------------------------------------------------
    # 06. cuDF-Polars GPU aggregation
    # ------------------------------------------------

    def polars_validation():

        import polars as pl

        # Create the Polars frame on CPU.
        # The group-by operation must execute on GPU.

        lf = pl.read_csv(
            str(csv_path)
        ).lazy()

        gpu_categories = (
            lf.group_by("category")
            .agg(
                pl.len().alias("total")
            )
            .collect(
                engine=pl.GPUEngine(
                    raise_on_fail=True
                )
            )
        )

        observed = {
            str(category): int(total)
            for category, total
            in gpu_categories.rows()
        }

        verify(
            "cuDF-Polars GPU category aggregation",
            observed == reference["classes"],
            observed,
        )

    run_stage(
        "cuDF-Polars GPU engine",
        polars_validation,
    )

    # ------------------------------------------------
    # 07. Dask-cuDF partitioned processing
    # ------------------------------------------------

    def dask_validation():

        import dask
        import dask_cudf

        distributed_frame = (
            dask_cudf.from_cudf(
                df,
                npartitions=4,
            )
        )

        # No external cluster or persistent service.
        with dask.config.set(
            scheduler="synchronous"
        ):
            totals = (
                distributed_frame
                .groupby("category")
                .size()
                .compute()
            )

            observed = {
                str(k): int(v)
                for k, v in totals
                .to_pandas()
                .items()
            }

        verify(
            "Dask-cuDF category aggregation",
            observed == reference["classes"],
            observed,
        )

        verify(
            "Dask-cuDF four partitions",
            distributed_frame.npartitions == 4,
            distributed_frame.npartitions,
        )

    run_stage(
        "Dask-cuDF processing",
        dask_validation,
    )

    # ------------------------------------------------
    # 08. cuML clustering
    # ------------------------------------------------

    def cuml_validation():

        from cuml.cluster import KMeans

        scores = df[
            "priority_score"
        ].to_cupy().astype(
            cp.float32
        ).reshape(-1, 1)

        model = KMeans(
            n_clusters=2,
            random_state=42,
            n_init=10,
            output_type="cupy",
        )

        labels = cp.asarray(
            model.fit_predict(scores)
        ).reshape(-1)

        centers = cp.asarray(
            model.cluster_centers_
        ).reshape(-1)

        extreme_cluster = cp.argmax(centers)

        detected = labels == extreme_cluster

        reference_mask = (
            scores.reshape(-1) > 1000
        )

        detected_count = int(
            detected.sum().item()
        )

        verify(
            "cuML clustering output size",
            labels.size == reference["rows"],
            int(labels.size),
        )

        verify(
            "cuML extreme priority cluster",
            bool(
                cp.array_equal(
                    detected,
                    reference_mask,
                ).item()
            ),
            {
                "detected": detected_count,
                "centers": cp.asnumpy(
                    centers
                ).tolist(),
            },
        )

    run_stage(
        "cuML GPU clustering",
        cuml_validation,
    )

    # ------------------------------------------------
    # 09. cuGraph ticket-category relationships
    # ------------------------------------------------

    def cugraph_validation():

        import cugraph

        category_codes = df[
            "category"
        ].astype("category").cat.codes

        edges = cudf.DataFrame({
            "src": category_codes.astype(
                "int32"
            ),
            "dst": (
                df["ticket_id"] + 1000
            ).astype("int32"),
        }).drop_duplicates()

        graph = cugraph.Graph(
            directed=False
        )

        graph.from_cudf_edgelist(
            edges,
            source="src",
            destination="dst",
            store_transposed=True,
        )

        pagerank = cugraph.pagerank(
            graph,
            max_iter=200,
            tol=1e-6,
        )

        expected_vertices = (
            int(df["ticket_id"].nunique())
            + int(df["category"].nunique())
        )

        verify(
            "cuGraph expected graph vertex count",
            len(pagerank) == expected_vertices,
            len(pagerank),
        )

        rank_sum = float(
            pagerank["pagerank"].sum()
        )

        verify(
            "cuGraph PageRank probability mass",
            math.isclose(
                rank_sum,
                1.0,
                abs_tol=1e-4,
            ),
            rank_sum,
        )

        verify(
            "cuGraph nonnegative PageRank",
            bool(
                (pagerank["pagerank"] >= 0)
                .all()
            ),
        )

    run_stage(
        "cuGraph GPU graph analytics",
        cugraph_validation,
    )

    # ------------------------------------------------
    # 10. CuPy Jaccard near-duplicate detection
    # ------------------------------------------------

    def jaccard_validation():

        # CPU tokenization, GPU similarity computation.

        messages = df[
            "customer_message"
        ].fillna("").to_arrow().to_pylist()

        shingle_sets = []

        for message in messages:

            words = re.findall(
                r"\w+",
                message.lower(),
            )

            shingles = {
                " ".join(words[i:i+3])
                for i in range(
                    max(1, len(words) - 2)
                )
            } if words else set()

            shingle_sets.append(shingles)

        vocabulary = sorted(
            set().union(*shingle_sets)
        )

        index = {
            token: idx
            for idx, token
            in enumerate(vocabulary)
        }

        host_matrix = np.zeros(
            (
                len(messages),
                len(vocabulary),
            ),
            dtype=np.float32,
        )

        for row_index, shingles in enumerate(
            shingle_sets
        ):
            for token in shingles:
                host_matrix[
                    row_index,
                    index[token],
                ] = 1.0

        gpu_matrix = cp.asarray(host_matrix)

        intersections = (
            gpu_matrix @ gpu_matrix.T
        )

        sizes = gpu_matrix.sum(axis=1)

        unions = (
            sizes[:, None]
            + sizes[None, :]
            - intersections
        )

        # Jaccard >= 0.8, using exact comparison
        # for these small integer-valued counts.

        matches = cp.triu(
            (unions > 0)
            & (
                5 * intersections
                >= 4 * unions
            ),
            k=1,
        )

        gpu_pairs = cp.asnumpy(
            cp.argwhere(matches)
        ).tolist()

        observed_pairs = sorted(gpu_pairs)

        verify(
            "CuPy Jaccard near-duplicate pairs",
            observed_pairs == sorted(
                reference["near_pairs"]
            ),
            len(observed_pairs),
        )

    run_stage(
        "CuPy GPU similarity",
        jaccard_validation,
    )

    # ------------------------------------------------
    # 11. Final integrity verification
    # ------------------------------------------------

    verify(
        "Atalla input CSV remains unchanged",
        hashlib.sha256(
            csv_path.read_bytes()
        ).hexdigest() == reference[
            "dataset_sha256"
        ],
    )

except Exception as exc:

    evidence["errors"].append({
        "stage": "GPU initialization or input loading",
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
    })

finally:

    passed_count = sum(
        check["passed"]
        for check in evidence["checks"]
    )

    total_count = len(evidence["checks"])

    evidence["counts"] = {
        "checks": total_count,
        "passed": passed_count,
        "failed": total_count - passed_count,
    }

    evidence["status"] = (
        "GPU_INTEGRATION_PASS"
        if total_count > 0
        and passed_count == total_count
        and not evidence["errors"]
        else "GPU_INTEGRATION_FAILED"
    )

    result_path.write_text(
        json.dumps(
            evidence,
            indent=2,
            default=str,
        )
    )

    print(
        "\nFINAL STATUS:",
        evidence["status"],
        flush=True,
    )

    print(
        "Checks:",
        passed_count,
        "/",
        total_count,
        flush=True,
    )
