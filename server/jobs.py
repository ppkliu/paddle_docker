"""Large files as jobs: upload once, ask for the progress, fetch the finished pages.

    POST   /jobs?layout=true          the file itself as the body -> {"jobId": ...}
    GET    /jobs/{id}                 state and progress
    GET    /jobs/{id}/result?from=1   finished pages from there on, in order
    DELETE /jobs/{id}

- The upload goes to disk piece by piece, and a PDF is read from disk page by page, so RAM
  does not grow with the size of the file.
- A job is done a few pages at a time through the same queue as /ocr. A small request waits
  for that many pages, not for the whole file, and jobs take turns.
- Every finished page is a file. After a restart a job goes on from the pages it has.
- A page that cannot be read is reported in failedPages; the other pages are still done.
"""

import asyncio
import contextlib
import dataclasses
import json
import logging
import re
import shutil
import time
import uuid
from collections import deque
from pathlib import Path
from typing import List, Optional

import fastapi
import ocr_api
import pydantic
from documents import PageError, open_source
from fastapi import HTTPException
from guard import MAX_DISCARD
from paddlex.inference.serving.infra import utils as serving_utils
from paddlex.inference.serving.infra.models import AIStudioResultResponse

log = logging.getLogger("ocr-serve")

PAGES_PER_TURN = 4
MAX_ATTEMPTS = 3  # of the same pages, counting the times the process died with them
MIN_FREE_DISK = 1 << 30
WRITE_SIZE = 4 << 20
MAX_RESULT_BYTES = 32 << 20  # of one answer; the rest comes with the next call
QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"
# Fields of an /ocr request that mean nothing here.
_NOT_FOR_JOBS = {"file", "logId", "visualize", "useCache"}


@dataclasses.dataclass
class JobSettings:
    dir: str = "/app/data/jobs"
    max_file_mb: int = 1024
    max_pages: int = 5000
    max_waiting: int = 100  # unfinished jobs
    keep_hours: float = 24  # after a job has ended


class JobStatus(pydantic.BaseModel):
    jobId: str
    status: str
    totalPages: int  # in the file
    pages: int  # to be done
    pagesDone: int
    failedPages: dict[int, str] = {}
    createdAt: float
    finishedAt: Optional[float] = None
    error: Optional[str] = None


class JobResult(pydantic.BaseModel):
    status: str
    ocrResults: List[ocr_api.Page]
    next: Optional[int] = None  # pass it as "from"; None = there is nothing more to come


class Job:
    """One directory: job.json, the uploaded file until the job ends, a file per page."""

    def __init__(self, folder: Path, **data):
        self.folder = folder
        self.id: str = folder.name
        self.file_type: str = data["file_type"]
        self.options: dict = data["options"]
        self.pages: list[int] = data["pages"]  # page numbers in the file, from 1
        self.total_pages: int = data["total_pages"]
        self.status: str = data.get("status", QUEUED)
        self.created: float = data.get("created") or time.time()
        self.finished: Optional[float] = data.get("finished")
        self.failed: dict[int, str] = {int(k): v for k, v in data.get("failed", {}).items()}
        self.error: Optional[str] = data.get("error")
        # The page the last turn began with, and how often a turn began with it.
        self.attempt: list[int] = data.get("attempt", [0, 0])
        self.done = {int(p.stem) for p in folder.glob("*.json") if p.stem.isdigit()}
        self.deleted = False

    @property
    def input(self) -> Path:
        return self.folder / "input"

    @property
    def ended(self) -> bool:
        return self.status in (DONE, FAILED)

    def page_file(self, number: int) -> Path:
        return self.folder / f"{number}.json"

    def left(self) -> list[int]:
        return [n for n in self.pages if n not in self.done and n not in self.failed]

    def save(self) -> None:
        _write(self.folder / "job.json", {
            "file_type": self.file_type, "options": self.options, "pages": self.pages,
            "total_pages": self.total_pages, "status": self.status, "created": self.created,
            "finished": self.finished, "failed": self.failed, "error": self.error,
            "attempt": self.attempt,
        })  # fmt: skip

    def end(self, error: Optional[str] = None) -> None:
        self.status = FAILED if error or not self.done else DONE
        self.error = error or (None if self.done else "No page could be read")
        self.finished = time.time()
        self.save()
        self.input.unlink(missing_ok=True)

    def view(self) -> JobStatus:
        return JobStatus(
            jobId=self.id, status=self.status, totalPages=self.total_pages, pages=len(self.pages),
            pagesDone=len(self.done), failedPages=self.failed, createdAt=self.created,
            finishedAt=self.finished, error=self.error,
        )  # fmt: skip

    def result(self, first: int, limit: int) -> JobResult:
        """Finished pages from page `first` on, up to the first one that is still to be done."""
        pages, size, following = [], 0, None
        for number in self.pages:
            if number < first or number in self.failed:
                continue
            if number not in self.done or len(pages) >= limit or size >= MAX_RESULT_BYTES:
                following = number
                break
            data = self.page_file(number).read_bytes()
            size += len(data)
            pages.append(json.loads(data))
        return JobResult(status=self.status, ocrResults=pages, next=following)


def _write(path: Path, value) -> None:
    """Never leaves half a file, also when the process is killed."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _reason(error: Exception) -> str:
    if isinstance(error, HTTPException):
        return str(error.detail)
    return f"Processing failed ({type(error).__name__})"


def _page_spec(numbers: list[int]) -> str:
    return ",".join(map(str, numbers))


class Jobs:
    """Keeps the jobs and works on them, one turn after another."""

    def __init__(self, settings: JobSettings, make_task, pipeline_for, call):
        self._settings = settings
        self._make_task = make_task  # request -> ocr_api.Task
        self._pipeline_for = pipeline_for  # task -> pipeline
        self._call = call  # runs a function in the inference thread
        self._dir = Path(settings.dir)
        self._jobs: dict[str, Job] = {}
        self._turns: deque[Job] = deque()
        self._uploads = 0
        self._news = asyncio.Event()

    def status(self) -> dict:
        return {"waiting": sum(not j.ended for j in self._jobs.values()), "kept": len(self._jobs)}

    def load(self) -> None:
        """Find the jobs of the previous run."""
        self._dir.mkdir(parents=True, exist_ok=True)
        for folder in self._dir.iterdir():
            if not re.fullmatch(r"[0-9a-f]{32}", folder.name):
                continue
            try:
                job = Job(folder, **json.loads((folder / "job.json").read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError):  # an upload that was cut off
                shutil.rmtree(folder, ignore_errors=True)
                continue
            self._jobs[job.id] = job
        waiting = [job for job in self._jobs.values() if not job.ended]
        self._turns.extend(sorted(waiting, key=lambda job: job.created))
        if waiting:
            log.info("jobs to go on with: %d", len(waiting))

    # -- requests ---------------------------------------------------------------------------

    def get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job; results are kept for a limited time")
        return job

    async def create(self, request: fastapi.Request) -> Job:
        try:
            return await self._create(request)
        except HTTPException:
            # Most clients read the answer only after sending everything; see guard.py.
            discarded = 0
            with contextlib.suppress(RuntimeError):  # it has been read already
                async for part in request.stream():
                    discarded += len(part)
                    if discarded > MAX_DISCARD:
                        break
            raise

    async def _create(self, request: fastapi.Request) -> Job:
        options = self._options(dict(request.query_params))
        # Before the first await, so that uploads at the same time are counted as well.
        if self._uploads + self.status()["waiting"] >= self._settings.max_waiting:
            raise HTTPException(429, "Too many unfinished jobs", {"Retry-After": "60"})
        self._uploads += 1
        folder = self._dir / uuid.uuid4().hex
        try:
            folder.mkdir(parents=True)
            head = await self._receive(request, folder / "input")
            file_type = {0: "PDF", 1: "IMAGE"}.get(options.get("fileType"))
            file_type = file_type or ("PDF" if b"%PDF-" in head else "IMAGE")
            pages, total = await serving_utils.call_async(
                self._inspect, folder / "input", file_type, options.get("pages")
            )
            job = Job(folder, file_type=file_type, options=options, pages=pages, total_pages=total)
            await serving_utils.call_async(job.save)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        finally:
            self._uploads -= 1
        self._jobs[job.id] = job
        self._turns.append(job)
        self._news.set()
        return job

    def delete(self, job: Job) -> None:
        job.deleted = True
        self._jobs.pop(job.id, None)
        if job in self._turns:  # otherwise a turn is using it, and removes it afterwards
            self._turns.remove(job)
            shutil.rmtree(job.folder, ignore_errors=True)
        elif job.ended:
            shutil.rmtree(job.folder, ignore_errors=True)

    def _options(self, query: dict) -> dict:
        allowed = set(ocr_api.Request.model_fields) - _NOT_FOR_JOBS
        unknown = sorted(set(query) - allowed)
        if unknown:
            raise HTTPException(422, f"Unknown parameters: {', '.join(unknown)}")
        try:
            if query.get("fileType", "").isdigit():
                query["fileType"] = int(query["fileType"])
            request = ocr_api.Request(file="-", **query)
        except pydantic.ValidationError as e:
            names = ", ".join(str(error["loc"][0]) for error in e.errors())
            raise HTTPException(422, f"Invalid value: {names}") from e
        self._make_task(request)  # refuses what this server cannot do
        return request.model_dump(include=set(query))

    async def _receive(self, request: fastapi.Request, path: Path) -> bytes:
        """Store the body; returns its beginning."""
        limit = self._settings.max_file_mb << 20
        too_large = HTTPException(
            413, f"File is larger than {self._settings.max_file_mb} MB (OCR_JOBS_MAX_FILE_MB)"
        )
        length = request.headers.get("content-length", "")
        if limit and length.isdigit() and int(length) > limit:
            raise too_large
        size, head, pending = 0, b"", bytearray()
        with open(path, "wb") as file:

            def flush(data):
                if shutil.disk_usage(path.parent).free < MIN_FREE_DISK + len(data):
                    raise HTTPException(507, "Not enough disk space for this file")
                file.write(data)

            async for part in request.stream():
                size += len(part)
                if 0 < limit < size:
                    raise too_large
                pending += part
                if len(head) < 1024:
                    head = bytes(pending[:1024])
                if len(pending) >= WRITE_SIZE:
                    data, pending = pending, bytearray()
                    await serving_utils.call_async(flush, data)
            await serving_utils.call_async(flush, pending)
        if not size:
            raise HTTPException(422, "The request has no body; send the file itself")
        return head

    def _inspect(self, path: Path, file_type: str, pages: Optional[str]) -> tuple[list[int], int]:
        try:
            source = open_source(path, file_type, self._settings.max_pages, pages)
        except PageError as e:
            raise HTTPException(422, str(e).replace("OCR_MAX_PAGES", "OCR_JOBS_MAX_PAGES")) from e
        except serving_utils.ImageTooLargeError as e:
            raise HTTPException(422, str(e)) from e
        except Exception as e:
            log.warning("cannot open the uploaded file: %s", e)
            raise HTTPException(422, "Invalid input file") from e
        try:
            return [source.page_number(i) for i in range(len(source))], source.total_pages
        finally:
            source.close()

    # -- work -------------------------------------------------------------------------------

    async def work(self) -> None:
        """Runs as long as the service does."""
        while True:
            self._remove_old()
            if not self._turns:
                self._news.clear()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._news.wait(), 600)
                continue
            job = self._turns.popleft()
            try:
                await self._turn(job)
            except Exception as e:  # e.g. a full disk; must not stop the other jobs
                log.exception("job %s stopped", job.id)
                with contextlib.suppress(OSError):
                    job.end(_reason(e))
            if job.deleted:
                shutil.rmtree(job.folder, ignore_errors=True)
            elif not job.ended:
                self._turns.append(job)

    async def _turn(self, job: Job) -> None:
        left = job.left()
        if left:
            count = job.attempt[1] + 1 if job.attempt[0] == left[0] else 1
            if count > MAX_ATTEMPTS:
                job.failed[left[0]] = "The service stopped while processing this page"
                job.attempt = [0, 0]
                return
            # After a failure one page at a time, so that only the bad page is given up.
            numbers = left[: PAGES_PER_TURN if count == 1 else 1]
            job.status, job.attempt = RUNNING, [left[0], count]
            await serving_utils.call_async(job.save)
            try:
                await self._call(self._process, job, numbers)
            except Exception as e:
                if len(numbers) == 1 and not job.deleted:
                    log.warning("job %s, page %d: %s", job.id, numbers[0], _reason(e))
                    job.failed[numbers[0]] = _reason(e)
            if numbers[0] in job.done or numbers[0] in job.failed:
                job.attempt = [0, 0]
        if not job.deleted and not job.left():
            await serving_utils.call_async(job.end)

    def _process(self, job: Job, numbers: list[int]) -> None:
        """In the inference thread."""
        if job.deleted:
            return
        task = self._make_task(ocr_api.Request(file="-", **job.options))
        pipeline = self._pipeline_for(task)
        source = open_source(job.input, job.file_type, 0, _page_spec(numbers))

        def page(index: int) -> None:
            number = numbers[index]
            if job.deleted or number in job.done:  # done before the GPU failed on another page
                return
            _write(job.page_file(number), ocr_api.process_page(pipeline, source, index, task))
            job.done.add(number)

        try:
            pipeline.run(page, len(numbers))
        finally:
            source.close()

    def _remove_old(self) -> None:
        oldest = time.time() - self._settings.keep_hours * 3600
        for job in [j for j in self._jobs.values() if j.ended and (j.finished or 0) < oldest]:
            self.delete(job)


def install(app, settings: JobSettings, make_task, pipeline_for) -> Jobs:
    """Add the /jobs routes and start working when the app starts."""
    ctx = app.state.context
    jobs = Jobs(settings, make_task, pipeline_for, lambda *args: ctx.pipeline.call(*args))
    start = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(app_):
        async with start(app_) as state:
            await serving_utils.call_async(jobs.load)
            worker = asyncio.create_task(jobs.work())
            try:
                yield state
            finally:
                worker.cancel()

    app.router.lifespan_context = lifespan

    def answer(result):
        return {"logId": serving_utils.generate_log_id(), "result": result}

    Status, Result = AIStudioResultResponse[JobStatus], AIStudioResultResponse[JobResult]
    options = {"response_model_exclude_none": True}

    @app.post("/jobs", operation_id="createJob", status_code=202, response_model=Status, **options)
    async def _create(request: fastapi.Request):
        return answer((await jobs.create(request)).view())

    @app.get("/jobs/{job_id}", operation_id="getJob", response_model=Status, **options)
    async def _get(job_id: str):
        return answer(jobs.get(job_id).view())

    @app.get("/jobs/{job_id}/result", operation_id="getJobResult", response_model=Result, **options)
    async def _result(
        job_id: str,
        first: int = fastapi.Query(1, alias="from", ge=1),
        limit: int = fastapi.Query(50, ge=1),
    ):
        job = jobs.get(job_id)
        try:
            return answer(await serving_utils.call_async(job.result, first, limit))
        except FileNotFoundError as e:
            raise HTTPException(404, "This job has just been deleted") from e

    @app.delete("/jobs/{job_id}", operation_id="deleteJob", response_model=Status, **options)
    async def _delete(job_id: str):
        job = jobs.get(job_id)
        jobs.delete(job)
        return answer(job.view())

    return jobs
