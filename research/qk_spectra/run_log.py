"""Keep completed measurements even when another worker fails."""

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from tempfile import NamedTemporaryFile


def run_batches(worker, jobs, out, workers):
    """Log each completion immediately. Publish a separate table in input order."""
    if out.exists():
        raise FileExistsError(f"{out} already exists. Choose a fresh --out path.")
    batches = {}
    failure = None
    with (
        NamedTemporaryFile(
            mode="w",
            newline="",
            dir=out.parent,
            prefix=f"{out.stem}-",
            suffix=".raw.csv",
            delete=False,
        ) as log,
        ProcessPoolExecutor(workers) as pool,
    ):
        print("Raw measurements", log.name, flush=True)
        futures = {pool.submit(worker, job): i for i, job in enumerate(jobs)}
        for future in as_completed(futures):
            if future.cancelled():
                continue
            if future.exception() is not None:
                # Drain work already running so its measurements survive, too.
                if failure is None:
                    failure = future.exception()
                    for other in futures:
                        other.cancel()
                continue
            result = future.result()
            batch = [result] if isinstance(result, dict) else result
            if not batches:
                fields = list(batch[0])
                writer = csv.DictWriter(log, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
            writer.writerows(batch)
            log.flush()
            batches[futures[future]] = batch
            print(f"{len(batches)}/{len(futures)}", flush=True)
    if failure is not None:
        raise failure
    if not batches or len(batches) != len(futures):
        raise ValueError("Incomplete run")
    rows = [row for i in range(len(futures)) for row in batches[i]]
    with out.open("x", newline="") as table:
        writer = csv.DictWriter(table, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows
