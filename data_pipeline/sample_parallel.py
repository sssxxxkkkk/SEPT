#!/usr/bin/env python3
import argparse
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tempfile


SUCCESS_FILENAME = "_SUCCESS.json"
STAGING_DIRNAME = ".incomplete"


def parse_gpu_ids(value: str):
    gpu_ids = [item.strip() for item in value.split(",") if item.strip()]

    if not gpu_ids:
        raise ValueError("No GPU IDs specified. Example: --gpu_ids 0,1,2")

    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"Duplicate GPU IDs found: {gpu_ids}")

    return gpu_ids


def resolve_executable(path: str):
    """Resolve Blender executable path or command name."""
    path = os.path.expanduser(path)

    if os.path.sep in path:
        path = os.path.abspath(path)

        if not os.path.isfile(path):
            raise FileNotFoundError(f"Blender executable not found: {path}")

        if not os.access(path, os.X_OK):
            raise PermissionError(f"Blender is not executable: {path}")

        return path

    found = shutil.which(path)

    if found is None:
        raise FileNotFoundError(
            f"Cannot find Blender command '{path}' in PATH. "
            "Please pass --blender /absolute/path/to/blender"
        )

    return os.path.abspath(found)


def normalize_relative_path(value: str):
    """Validate and normalize a path relative to raw/."""
    path = Path(value)

    if path.is_absolute() or ".." in path.parts:
        raise ValueError(
            f"--required_file must be a safe path relative to raw/: {value}"
        )

    normalized = path.as_posix().lstrip("./")

    if not normalized:
        raise ValueError("--required_file cannot be empty")

    return normalized


def get_final_output_dir(output_dir, index):
    return Path(output_dir) / f"{index:08d}"


def get_work_output_dir(staging_dir, index):
    return Path(staging_dir) / f"{index:08d}"


def collect_nonempty_files(raw_dir):
    """Return non-empty file paths relative to raw_dir."""
    raw_dir = Path(raw_dir)

    if not raw_dir.is_dir():
        return set()

    files = set()

    for path in raw_dir.rglob("*"):
        try:
            if path.is_file() and path.stat().st_size > 0:
                files.add(path.relative_to(raw_dir).as_posix())
        except FileNotFoundError:
            continue

    return files


def validate_raw_output(raw_dir, required_files, min_output_files):
    """Validate a generated raw directory."""
    raw_dir = Path(raw_dir)

    if not raw_dir.is_dir():
        return False, f"raw directory does not exist: {raw_dir}"

    existing_files = collect_nonempty_files(raw_dir)

    if len(existing_files) < min_output_files:
        return (
            False,
            f"only {len(existing_files)} non-empty files; "
            f"minimum required is {min_output_files}",
        )

    missing_files = sorted(set(required_files) - existing_files)

    if missing_files:
        preview = ", ".join(missing_files[:10])

        if len(missing_files) > 10:
            preview += f", ... ({len(missing_files)} missing in total)"

        return False, f"missing or empty required files: {preview}"

    return True, f"{len(existing_files)} non-empty files"


def load_success_marker(example_dir):
    marker_path = Path(example_dir) / SUCCESS_FILENAME

    if not marker_path.is_file():
        return None

    try:
        with marker_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError):
        return None

    return data if isinstance(data, dict) else None


def is_marked_complete(
    output_dir,
    index,
    required_files,
    min_output_files,
):
    example_dir = get_final_output_dir(output_dir, index)
    marker = load_success_marker(example_dir)

    if marker is None:
        return False, "success marker missing or invalid"

    if marker.get("index") != index:
        return False, "success marker index does not match directory index"

    valid, reason = validate_raw_output(
        example_dir / "raw",
        required_files=required_files,
        min_output_files=min_output_files,
    )

    if not valid:
        return False, f"success marker exists but output is invalid: {reason}"

    return True, reason


def write_success_marker(
    example_dir,
    index,
    gpu_id,
    retries,
    args,
    source,
    validation_reason,
):
    """Atomically write a success marker inside an example directory."""
    example_dir = Path(example_dir)
    marker_path = example_dir / SUCCESS_FILENAME
    temporary_path = example_dir / f".{SUCCESS_FILENAME}.tmp"

    payload = {
        "index": index,
        "status": "complete",
        "source": source,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "gpu_id": None if gpu_id is None else str(gpu_id),
        "retries": retries,
        "worker_script": args.worker_script,
        "blender": args.blender,
        "validation": validation_reason,
    }

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary_path, marker_path)


def remove_path(path):
    path = Path(path)

    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path, ignore_errors=True)

def create_job_ram_scratch(args, index, attempt_number):
    """Create one RAM scratch directory for one Blender attempt."""
    if not args.ram_scratch_root:
        return None

    ram_root = Path(args.ram_scratch_root)

    try:
        ram_root.mkdir(parents=True, exist_ok=True)

        if not ram_root.is_dir() or not os.access(ram_root, os.W_OK):
            raise OSError(f"RAM scratch root is not writable: {ram_root}")

        return Path(
            tempfile.mkdtemp(
                prefix=f"{index:08d}_attempt{attempt_number}_",
                dir=ram_root,
            )
        )

    except Exception as exc:
        print(
            f"Warning: failed to create RAM scratch under {ram_root}: "
            f"{type(exc).__name__}: {exc}. "
            "Falling back to default disk scratch."
        )
        return None


def cleanup_job_ram_scratch(job):
    ram_scratch_dir = job.get("ram_scratch_dir")

    if ram_scratch_dir is not None:
        remove_path(ram_scratch_dir)


def promote_work_output(work_output_dir, final_output_dir, staging_dir, index):
    """
    Move a completed staging directory to its final location.

    The previous final directory is temporarily moved aside so that a failure
    during promotion does not destroy the old data.
    """
    work_output_dir = Path(work_output_dir)
    final_output_dir = Path(final_output_dir)
    backup_dir = Path(staging_dir) / f".previous_{index:08d}"

    remove_path(backup_dir)

    if final_output_dir.exists() or final_output_dir.is_symlink():
        os.replace(final_output_dir, backup_dir)

    try:
        os.replace(work_output_dir, final_output_dir)
    except Exception:
        if (
            backup_dir.exists()
            and not final_output_dir.exists()
            and not final_output_dir.is_symlink()
        ):
            os.replace(backup_dir, final_output_dir)

        raise
    else:
        remove_path(backup_dir)


def build_worker_command(args, worker_path, raw_dir):
    command = [
        args.blender,
        "-b",
        "--python-exit-code",
        "1",
        "--python",
        worker_path,
        "--",
        f"--job-dir={raw_dir}",
        f"--kubasic_assets={args.kubasic_assets}",
        f"--gso_assets={args.gso_assets}",
        f"--hdri_assets={args.hdri_assets}",
        f"--gpu_backend={args.gpu_backend}",
        f"--samples_per_pixel={args.samples_per_pixel}",
    ]

    if args.use_gpu:
        command.append("--use_gpu")

    if args.adaptive_sampling:
        command.append("--adaptive_sampling")

    if not args.use_denoising:
        command.append("--no_denoise")


    if args.panning:
        command.append("--camera=linear_movement_linear_lookat")
    else:
        command.append("--camera=linear_movement")

    return command




def start_render_process(index, gpu_id, retries, args, worker_path):
    final_output_dir = get_final_output_dir(args.output_dir, index)
    work_output_dir = get_work_output_dir(args.staging_dir, index)
    raw_dir = work_output_dir / "raw"
    log_path = Path(args.log_dir) / f"{index:08d}.log"

    remove_path(work_output_dir)
    work_output_dir.mkdir(parents=True, exist_ok=True)

    attempt_number = retries + 1

    ram_scratch_dir = create_job_ram_scratch(
        args=args,
        index=index,
        attempt_number=attempt_number,
    )

    env = os.environ.copy()

    if args.use_gpu:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["KUBRIC_USE_GPU"] = "1"
    else:
        env["KUBRIC_USE_GPU"] = "0"

    if ram_scratch_dir is not None:
        env["KUBRIC_RAM_SCRATCH_ROOT"] = str(ram_scratch_dir)

        env["TMPDIR"] = str(ram_scratch_dir)
        env["TEMP"] = str(ram_scratch_dir)
        env["TMP"] = str(ram_scratch_dir)

        env["XDG_CACHE_HOME"] = str(ram_scratch_dir / "xdg_cache")
        env["BLENDER_USER_CONFIG"] = str(ram_scratch_dir / "blender_config")
        env["BLENDER_USER_CACHE"] = str(ram_scratch_dir / "blender_cache")
    else:
        env.pop("KUBRIC_RAM_SCRATCH_ROOT", None)
        env.pop("TMPDIR", None)
        env.pop("TEMP", None)
        env.pop("TMP", None)

    command = build_worker_command(args, worker_path, raw_dir)


    started_at = datetime.now().astimezone()
    started_monotonic = time.monotonic()

    log_file = log_path.open(
        "a",
        encoding="utf-8",
        buffering=1,
    )
    log_file.write("\n" + "=" * 80 + "\n")
    log_file.write(f"Example: {index}\n")
    log_file.write(f"Attempt: {attempt_number}\n")
    log_file.write(f"Start time: {started_at.isoformat(timespec='seconds')}\n")
    log_file.write(f"Physical GPU: {gpu_id}\n")
    log_file.write(f"Staging output: {work_output_dir}\n")
    log_file.write(f"Final output: {final_output_dir}\n")
    log_file.write(f"RAM scratch: {ram_scratch_dir}\n")
    log_file.write(f"Command: {shlex.join(command)}\n")
    log_file.write("=" * 80 + "\n")

    print("=" * 80)
    print(
        f"Starting example {index} "
        f"(attempt {attempt_number}) on physical GPU {gpu_id} "
        f"at {started_at.isoformat(timespec='seconds')}"
    )
    print(f"Staging output: {raw_dir}")
    print(f"Final output: {final_output_dir}")
    print(f"RAM scratch: {ram_scratch_dir}")
    print(f"Log: {log_path}")
    print(f"Command: {shlex.join(command)}")

    try:
        proc = subprocess.Popen(
            command,
            cwd=args.script_dir,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception:
        close_log_file({"log_file": log_file})
        remove_path(ram_scratch_dir)
        raise

    return {
        "index": index,
        "gpu_id": gpu_id,
        "retries": retries,
        "attempt_number": attempt_number,
        "started_at": started_at,
        "started_monotonic": started_monotonic,
        "proc": proc,
        "raw_dir": raw_dir,
        "work_output_dir": work_output_dir,
        "final_output_dir": final_output_dir,
        "log_path": log_path,
        "log_file": log_file,
        "ram_scratch_dir": ram_scratch_dir,
    }



def cleanup_failed_output(output_dir):
    remove_path(output_dir)


def get_next_task(task_queue, retry_queue):
    """Return a ready retry first; otherwise return a new task."""
    now = time.monotonic()

    for _ in range(len(retry_queue)):
        task = retry_queue.popleft()

        if task["ready_at"] <= now:
            return task

        retry_queue.append(task)

    if task_queue:
        return task_queue.popleft()

    return None


def close_log_file(job):
    try:
        job["log_file"].close()
    except Exception:
        pass


def signal_process_group(proc, sig):
    if proc.poll() is not None:
        return

    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except ProcessLookupError:
        pass


def format_indices(indices, limit=100):
    indices = list(indices)

    if not indices:
        return "(none)"

    text = ", ".join(f"{index:08d}" for index in indices[:limit])

    if len(indices) > limit:
        text += f", ... ({len(indices)} total)"

    return text


def format_duration(seconds):
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours}h {minutes}m {seconds}s"

    if minutes:
        return f"{minutes}m {seconds}s"

    return f"{seconds}s"


def print_index_runtime(job, status):
    ended_at = datetime.now().astimezone()
    elapsed_seconds = time.monotonic() - job["started_monotonic"]

    text = (
        f"Index {job['index']:08d} {status}. "
        f"attempt={job['attempt_number']}, "
        f"gpu={job['gpu_id']}, "
        f"start={job['started_at'].isoformat(timespec='seconds')}, "
        f"end={ended_at.isoformat(timespec='seconds')}, "
        f"elapsed={format_duration(elapsed_seconds)}"
    )

    print(text)

    try:
        job["log_file"].write("\n" + "-" * 80 + "\n")
        job["log_file"].write(text + "\n")
        job["log_file"].write("-" * 80 + "\n")
        job["log_file"].flush()
    except Exception:
        pass

    return elapsed_seconds


def stop_running_jobs(running):
    """Stop Blender process groups and remove their staging outputs."""
    for job in running:
        signal_process_group(job["proc"], signal.SIGTERM)

    deadline = time.time() + 8

    for job in running:
        proc = job["proc"]

        if proc.poll() is None:
            try:
                remaining = max(0.1, deadline - time.time())
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                signal_process_group(proc, signal.SIGKILL)

                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                
        print_index_runtime(job, status="interrupted")
        close_log_file(job)
        cleanup_failed_output(job["work_output_dir"])
        cleanup_job_ram_scratch(job)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    ap = argparse.ArgumentParser(
        description=(
            "Parallel Kubric renderer with atomic output promotion, "
            "resume support, and one Blender process per GPU."
        )
    )

    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--start_index", type=int, required=True)
    ap.add_argument("--end_index", type=int, required=True)
    ap.add_argument("--worker_script", default="event_kubric_worker")
    ap.add_argument("--panning", action="store_true")

    ap.add_argument(
        "--use_gpu",
        action="store_true",
        help="Enable GPU rendering in Blender.",
    )

    ap.add_argument(
        "--kubasic_assets",
        default=os.path.join(
            script_dir,
            "kubric",
            "assets_manifests",
            "KuBasic.json",
        ),
    )
    ap.add_argument(
        "--gso_assets",
        default=os.path.join(
            script_dir,
            "kubric",
            "assets_manifests",
            "GSO.json",
        ),
    )
    ap.add_argument(
        "--hdri_assets",
        default=os.path.join(
            script_dir,
            "kubric",
            "assets_manifests",
            "HDRI_haven.json",
        ),
    )

    ap.add_argument(
        "--blender",
        default=os.environ.get("BLENDER", "blender"),
        help="Path to Blender executable.",
    )

    ap.add_argument(
        "--gpu_ids",
        default="0,1,2",
        help="Comma-separated physical GPU IDs, e.g. 0,1,2",
    )
    
    ap.add_argument(
    "--jobs_per_gpu",
    type=int,
    default=1,
    help=(
        "Maximum concurrent Blender processes assigned to each GPU. "
        "For example, --jobs_per_gpu 2 allows two jobs per GPU."
    ),
    )

    ap.add_argument(
        "--gpu_backend",
        choices=["auto", "optix", "cuda"],
        default="auto",
        help=(
            "Cycles GPU backend. "
            "'auto' tries OptiX first and falls back to CUDA; "
            "'optix' requires OptiX; "
            "'cuda' forces CUDA."
        ),
    )

    ap.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help=(
            "Total concurrent Blender processes. "
            "Default: number of GPUs multiplied by --jobs_per_gpu."
        ),
    )

    ap.add_argument(
        "--retry_sleep",
        type=int,
        default=30,
        help="Seconds to wait before retrying a failed example.",
    )
    ap.add_argument(
        "--max_retries",
        type=int,
        default=5,
        help=(
            "Maximum retries after the initial attempt. "
            "Set -1 for unlimited retries."
        ),
    )

    ap.add_argument(
        "--min_output_files",
        type=int,
        default=1,
        help=(
            "Minimum number of non-empty files required under raw/. "
            "For strict validation, also use --reference_index or "
            "--required_file."
        ),
    )
    ap.add_argument(
        "--required_file",
        action="append",
        default=[],
        help=(
            "A required non-empty file path relative to raw/. "
            "May be specified multiple times."
        ),
    )
    ap.add_argument(
        "--reference_index",
        type=int,
        default=None,
        help=(
            "Use all non-empty files from this known-complete existing "
            "example as the required output manifest."
        ),
    )
    ap.add_argument(
        "--adopt_existing",
        action="store_true",
        help=(
            "For existing directories without _SUCCESS.json, validate them "
            "using --reference_index/--required_file and write success markers "
            "instead of regenerating them."
        ),
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Regenerate every index, even when a valid success marker exists.",
    )
    ap.add_argument(
        "--scan_only",
        action="store_true",
        help=(
            "Only show which examples are complete, adoptable, or pending. "
            "Do not write markers and do not start Blender."
        ),
    )
    ap.add_argument(
    "--ram_scratch_root",
    default=os.environ.get(
        "KUBRIC_RAM_SCRATCH_ROOT",
        "/dev/shm/kubric_ram_scratch",
    ),
    help=(
        "Root directory for per-job Blender RAM scratch. "
        "Use an empty string to disable RAM scratch."
    ),
)
    ap.add_argument(
        "--adaptive_sampling",
        action="store_true",
        help="Pass --adaptive_sampling to event_kubric_worker.",
    )

    ap.add_argument(
        "--samples_per_pixel",
        type=int,
        default=64,
        help="Pass --samples_per_pixel to event_kubric_worker.",
    )

    ap.add_argument(
        "--no_denoise",
        dest="use_denoising",
        action="store_false",
        help="Pass --no_denoise to event_kubric_worker.",
    )
    
    ap.set_defaults(use_denoising=True)

    args = ap.parse_args()

    if args.start_index >= args.end_index:
        raise ValueError("--start_index must be smaller than --end_index")

    if args.retry_sleep < 0:
        raise ValueError("--retry_sleep must be >= 0")

    if args.max_retries < -1:
        raise ValueError("--max_retries must be >= -1")

    if args.min_output_files < 1:
        raise ValueError("--min_output_files must be >= 1")

    args.script_dir = script_dir
    args.output_dir = os.path.abspath(args.output_dir)
    args.log_dir = os.path.join(args.output_dir, "logs")
    args.staging_dir = os.path.join(args.output_dir, STAGING_DIRNAME)
    args.blender = resolve_executable(args.blender)

    args.kubasic_assets = os.path.abspath(
        os.path.expanduser(args.kubasic_assets)
    )
    args.gso_assets = os.path.abspath(
        os.path.expanduser(args.gso_assets)
    )
    args.hdri_assets = os.path.abspath(
        os.path.expanduser(args.hdri_assets)
    )

    for label, path in [
        ("KuBasic assets", args.kubasic_assets),
        ("GSO assets", args.gso_assets),
        ("HDRI assets", args.hdri_assets),
    ]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} file not found: {path}")

    worker_filename = args.worker_script

    if not worker_filename.endswith(".py"):
        worker_filename += ".py"

    worker_path = os.path.abspath(
        os.path.join(
            script_dir,
            "kubric",
            "challenges",
            "movi",
            worker_filename,
        )
    )

    if not os.path.isfile(worker_path):
        raise FileNotFoundError(f"Worker script not found: {worker_path}")

    gpu_ids = parse_gpu_ids(args.gpu_ids)

    if args.jobs_per_gpu < 1:
        raise ValueError("--jobs_per_gpu must be >= 1")
    
    gpu_slots = gpu_ids * args.jobs_per_gpu

    if args.num_workers is None:
        args.num_workers = len(gpu_slots)

    if args.num_workers < 1:
        raise ValueError("--num_workers must be >= 1")

    if args.num_workers > len(gpu_slots):
        print(
            f"Warning: num_workers={args.num_workers} exceeds "
            f"available GPU slots={len(gpu_slots)}. "
            f"Using {len(gpu_slots)} workers instead."
        )
        args.num_workers = len(gpu_slots)
        
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.staging_dir, exist_ok=True)

    required_files = {
        normalize_relative_path(value)
        for value in args.required_file
    }

    if args.reference_index is not None:
        reference_raw_dir = (
            get_final_output_dir(args.output_dir, args.reference_index)
            / "raw"
        )
        reference_files = collect_nonempty_files(reference_raw_dir)

        if not reference_files:
            raise ValueError(
                "The reference example has no non-empty files: "
                f"{reference_raw_dir}"
            )

        required_files.update(reference_files)

        print(
            f"Reference example {args.reference_index:08d}: "
            f"{len(reference_files)} required files loaded."
        )

    if args.adopt_existing and not required_files:
        raise ValueError(
            "--adopt_existing requires --reference_index and/or "
            "one or more --required_file arguments. "
            "This prevents an incomplete legacy directory from being "
            "incorrectly marked complete."
        )

    task_queue = deque()
    retry_queue = deque()

    skipped_indices = []
    adoptable_indices = []
    adopted_indices = []
    pending_indices = []
    invalid_marked_indices = []

    for index in range(args.start_index, args.end_index):
        final_output_dir = get_final_output_dir(args.output_dir, index)

        if args.force:
            task_queue.append(
                {
                    "index": index,
                    "retries": 0,
                    "ready_at": 0.0,
                }
            )
            pending_indices.append(index)
            continue

        marked_complete, _ = is_marked_complete(
            args.output_dir,
            index,
            required_files=required_files,
            min_output_files=args.min_output_files,
        )

        if marked_complete:
            skipped_indices.append(index)
            continue

        if (
            (final_output_dir / SUCCESS_FILENAME).exists()
            and not marked_complete
        ):
            invalid_marked_indices.append(index)

        if args.adopt_existing and final_output_dir.is_dir():
            valid_existing, validation_reason = validate_raw_output(
                final_output_dir / "raw",
                required_files=required_files,
                min_output_files=args.min_output_files,
            )

            if valid_existing:
                if args.scan_only:
                    adoptable_indices.append(index)
                else:
                    write_success_marker(
                        example_dir=final_output_dir,
                        index=index,
                        gpu_id=None,
                        retries=0,
                        args=args,
                        source="legacy-existing-output",
                        validation_reason=validation_reason,
                    )
                    adopted_indices.append(index)

                continue

        task_queue.append(
            {
                "index": index,
                "retries": 0,
                "ready_at": 0.0,
            }
        )
        pending_indices.append(index)

    print("=" * 80)
    print("Resume scan")
    print(f"Range: [{args.start_index}, {args.end_index})")
    print(f"Already complete: {len(skipped_indices)}")
    print(f"Adopted existing: {len(adopted_indices)}")
    print(f"Adoptable in scan-only mode: {len(adoptable_indices)}")
    print(f"Pending generation: {len(pending_indices)}")

    if invalid_marked_indices:
        print(
            "Invalid marked outputs that will be regenerated: "
            f"{format_indices(invalid_marked_indices)}"
        )

    if args.scan_only:
        print(f"Complete indices: {format_indices(skipped_indices)}")
        print(f"Adoptable indices: {format_indices(adoptable_indices)}")
        print(f"Pending indices: {format_indices(pending_indices)}")
        print("=" * 80)
        return

    if not task_queue:
        print("Nothing to generate.")
        print("=" * 80)
        return

    free_gpus = deque(gpu_slots[:args.num_workers])
    running = []

    completed = 0
    failed = 0
    failed_indices = []

    print("=" * 80)
    print("Parallel Kubric renderer started")
    print(f"Blender: {args.blender}")
    print(f"Physical GPUs: {gpu_ids}")
    print(f"Jobs per GPU: {args.jobs_per_gpu}")
    print(f"Active GPU slots: {list(free_gpus)}")
    print(f"Workers: {args.num_workers}")
    print(f"GPU backend: {args.gpu_backend}")
    print(f"Workers: {args.num_workers}")
    print(f"Examples to generate: {len(task_queue)}")
    print(f"Logs: {args.log_dir}")
    print(f"Staging: {args.staging_dir}")
    print("=" * 80)

    try:
        while task_queue or retry_queue or running:
            while free_gpus:
                task = get_next_task(task_queue, retry_queue)

                if task is None:
                    break

                gpu_id = free_gpus.popleft()

                try:
                    job = start_render_process(
                        index=task["index"],
                        gpu_id=gpu_id,
                        retries=task["retries"],
                        args=args,
                        worker_path=worker_path,
                    )
                except Exception:
                    free_gpus.appendleft(gpu_id)
                    raise

                running.append(job)

            for job in running[:]:
                ret = job["proc"].poll()

                if ret is None:
                    continue

                running.remove(job)
                free_gpus.append(job["gpu_id"])

                failure_reason = None

                if ret == 0:
                    valid_output, validation_reason = validate_raw_output(
                        job["raw_dir"],
                        required_files=required_files,
                        min_output_files=args.min_output_files,
                    )

                    if valid_output:
                        try:
                            write_success_marker(
                                example_dir=job["work_output_dir"],
                                index=job["index"],
                                gpu_id=job["gpu_id"],
                                retries=job["retries"],
                                args=args,
                                source="renderer",
                                validation_reason=validation_reason,
                            )

                            promote_work_output(
                                work_output_dir=job["work_output_dir"],
                                final_output_dir=job["final_output_dir"],
                                staging_dir=args.staging_dir,
                                index=job["index"],
                            )
                        except Exception as exc:
                            failure_reason = (
                                "output promotion failed: "
                                f"{type(exc).__name__}: {exc}"
                            )
                        else:
                            completed += 1
                            print_index_runtime(job, status="completed")
                            close_log_file(job)
                            cleanup_job_ram_scratch(job)

                            print(
                                f"Completed example {job['index']} "
                                f"on GPU {job['gpu_id']}. "
                                f"completed={completed}"
                            )
                            continue
                    else:
                        failure_reason = (
                            "worker exited with code 0, but output validation "
                            f"failed: {validation_reason}"
                        )
                else:
                    failure_reason = f"Blender exited with code {ret}"

                print_index_runtime(job, status="failed")
                close_log_file(job)

                print(
                    f"Failed example {job['index']} on GPU {job['gpu_id']}: "
                    f"{failure_reason}"
                )
                print(f"See log: {job['log_path']}")

                cleanup_failed_output(job["work_output_dir"])
                cleanup_job_ram_scratch(job)

                can_retry = (
                    args.max_retries == -1
                    or job["retries"] < args.max_retries
                )

                if can_retry:
                    next_retries = job["retries"] + 1
                    retry_text = (
                        "unlimited"
                        if args.max_retries == -1
                        else str(args.max_retries)
                    )

                    print(
                        f"Retrying example {job['index']} "
                        f"({next_retries}/{retry_text}) "
                        f"after {args.retry_sleep}s."
                    )

                    retry_queue.append(
                        {
                            "index": job["index"],
                            "retries": next_retries,
                            "ready_at": (
                                time.monotonic()
                                + args.retry_sleep
                            ),
                        }
                    )
                else:
                    failed += 1
                    failed_indices.append(job["index"])

                    print(
                        f"Example {job['index']} permanently failed "
                        f"after {job['retries']} retries."
                    )

            if task_queue or retry_queue or running:
                time.sleep(1)

    except KeyboardInterrupt:
        print("\nReceived Ctrl+C. Stopping active Blender jobs...")
        stop_running_jobs(running)
        sys.exit(130)
    except Exception:
        print(
            "\nUnexpected controller error. "
            "Stopping active Blender jobs...",
            file=sys.stderr,
        )
        stop_running_jobs(running)
        raise

    print("=" * 80)
    print(
        f"Finished. completed={completed}, "
        f"failed={failed}, "
        f"previously_complete={len(skipped_indices)}, "
        f"adopted={len(adopted_indices)}"
    )

    failed_file = Path(args.output_dir) / "failed_indices.txt"

    if failed_indices:
        failed_file.write_text(
            "\n".join(f"{index:08d}" for index in failed_indices) + "\n",
            encoding="utf-8",
        )
        print(f"Failed indices: {format_indices(failed_indices)}")
        print(f"Failed-index file: {failed_file}")
    else:
        failed_file.unlink(missing_ok=True)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
