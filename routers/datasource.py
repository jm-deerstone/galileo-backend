import datetime
import traceback

from fastapi import APIRouter
from fastapi.responses import FileResponse

from config import SNAPSHOT_BASE
from shemas.datasource import DataSourceWithSnapshotRead, SnapshotRead, ActiveSnapshotSet, RowsInsertRequest, \
    SnapshotSummary, ColumnSummary, DataSourceRead

# backend/main.py
import base64
import csv
import io
import json
import os
import re
from datetime import datetime
import matplotlib


matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sqlalchemy.orm import Session
from typing import List
import pandas as pd


from fastapi import HTTPException, Depends, UploadFile, File, Form, Query

from db import get_db
from models import DataSource, Snapshot, Preprocess
from fastapi.responses import StreamingResponse

from logger import logger
import ydata_profiling
router = APIRouter()


@router.get("/datasources/", response_model=List[DataSourceWithSnapshotRead])
async def list_datasources(db: Session = Depends(get_db)):
    """
    Retrieve all datasource records.
    """
    return db.query(DataSource).all()

@router.get("/datasources/{ds_id}", response_model=DataSourceRead)
async def read_datasource(
        ds_id: str,
        db: Session = Depends(get_db)
):
    ds = db.get(DataSource, ds_id)
    if not ds:
        raise HTTPException(status_code=404, detail="DataSource not found")
    return ds

@router.post(
    "/datasources/with-snapshot/",
    response_model=DataSourceWithSnapshotRead,
    summary="Create a new datasource, upload its initial CSV, and record schema"
)
async def create_datasource_with_snapshot(
        name: str = Form(...),
        file: UploadFile = File(...),
        db: Session = Depends(get_db),
):
    # 1) Create DataSource row
    ds = DataSource(name=name)
    db.add(ds)
    db.flush()  # assign ds.id

    # 2) Read CSV bytes and introspect schema with pandas
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))

    schema = {"columns": []}

    for column in df.columns:
        series = df[column]
        # Convert all to string for regex testing (skip NaN by treating them as non-matching)
        str_vals = series.fillna("").astype(str)

        # Check for full timestamp format
        is_datetime = bool(
            str_vals.map(lambda v: bool(re.fullmatch(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}', v)))
            .all()
        )
        # Check for date-only format
        is_date = bool(
            str_vals.map(lambda v: bool(re.fullmatch(r'\d{4}-\d{2}-\d{2}', v)))
            .all()
        )

        # Decide dtype
        if is_datetime:
            inferred_type = 'datetime64'
        elif is_date:
            inferred_type = 'date'
        else:
            inferred_type = pd.api.types.infer_dtype(series, skipna=True)

        # Append to schema
        schema["columns"].append({
            "name": column,
            "dtype": inferred_type,
            "null_count": int(series.isna().sum())
        })

    ds.schema_json = json.dumps(schema)

    # 3) Persist file under datasources/{id}/
    dest_dir = os.path.join(SNAPSHOT_BASE, ds.id)
    os.makedirs(dest_dir, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    filename = f"{timestamp}_{file.filename}"
    full_path = os.path.join(dest_dir, filename)
    with open(full_path, "wb") as out:
        out.write(content)

    # 4) Create initial Snapshot row
    snap = Snapshot(datasource_id=ds.id, path=full_path)
    db.add(snap)

    # 5) Commit transaction and return
    db.commit()
    db.refresh(ds)
    return ds
# Additional CRUD endpoints follow similarly
@router.get(
    "/datasources/{datasource_id}/with-snapshot/",
    response_model=DataSourceWithSnapshotRead,
    summary="Get datasource with its schema and snapshots"
)
def get_datasource_with_snapshot(
        datasource_id: str,
        db: Session = Depends(get_db)
):
    ds = db.query(DataSource).filter_by(id=datasource_id).first()
    if not ds:
        raise HTTPException(404, "Datasource not found")
    # snapshots will be auto-loaded via relationship
    return ds

@router.get(
    "/datasources/{datasource_id}/snapshots/{snapshot_id}/download",
    summary="Download a snapshot CSV file"
)
def download_snapshot(
        datasource_id: str,
        snapshot_id: str,
        db: Session = Depends(get_db)
):
    snap = (
        db.query(Snapshot)
        .filter_by(id=snapshot_id, datasource_id=datasource_id)
        .first()
    )
    if not snap:
        raise HTTPException(404, "Snapshot not found")
    # ensure file still exists
    if not os.path.isfile(snap.path):
        raise HTTPException(404, "File missing on server")
    return FileResponse(snap.path, filename=os.path.basename(snap.path))

@router.post(
    "/datasources/{datasource_id}/snapshots/",
    response_model=SnapshotRead,
    summary="Upload a new CSV snapshot to an existing datasource (schema must match)"
)
async def upload_snapshot_to_datasource(
        datasource_id: str,
        file: UploadFile = File(...),
        db: Session = Depends(get_db),
):
    # 1) Lookup the existing DataSource
    ds: DataSource = db.query(DataSource).filter_by(id=datasource_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Datasource not found")

    # 2) Parse stored schema
    try:
        stored = json.loads(ds.schema_json or '{"columns": []}')["columns"]
        stored_cols = [(c["name"], c["dtype"]) for c in stored]
    except Exception:
        raise HTTPException(status_code=500, detail="Invalid stored schema")

    # 3) Read the uploaded CSV and infer its schema
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    inferred_cols: list[tuple[str,str]] = []
    for col in df.columns:
        series = df[col]
        str_vals = series.fillna("").astype(str)
        is_datetime = bool(
            str_vals.map(lambda v: bool(re.fullmatch(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}', v))).all()
        )
        is_date = bool(
            str_vals.map(lambda v: bool(re.fullmatch(r'\d{4}-\d{2}-\d{2}', v))).all()
        )
        if is_datetime:
            dtype = "datetime64"
        elif is_date:
            dtype = "date"
        else:
            dtype = pd.api.types.infer_dtype(series, skipna=True)
        inferred_cols.append((col, dtype))

    # 4) Validate schema match
    if stored_cols != inferred_cols:
        raise HTTPException(
            status_code=400,
            detail=f"Schema mismatch: expected {stored_cols}, got {inferred_cols}"
        )

    # 5) Persist file in filesystem
    dest_dir = os.path.join(SNAPSHOT_BASE, datasource_id)
    os.makedirs(dest_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    filename = f"{ts}_{file.filename}"
    full_path = os.path.join(dest_dir, filename)
    with open(full_path, "wb") as out:
        out.write(content)

    # 6) Create Snapshot record
    snap = Snapshot(datasource_id=datasource_id, path=full_path)
    db.add(snap)
    db.commit()
    db.refresh(snap)

    return snap

@router.post(
    "/datasources/{ds_id}/active_snapshot/",
    response_model=DataSourceWithSnapshotRead,
)
def set_active_snapshot(
        ds_id: str,
        body: ActiveSnapshotSet,
        db: Session = Depends(get_db),
):
    # 1) must exist
    ds = db.get(DataSource, ds_id)
    if not ds:
        raise HTTPException(404, "Datasource not found")

    # 2) ensure it's a root datasource (not output of any preprocess)
    upstream = (
        db.query(Preprocess)
        .filter(Preprocess.datasource_child_id == ds_id)
        .first()
    )
    if upstream:
        raise HTTPException(
            400,
            "Only root datasources (never produced by a preprocess) may have an active snapshot",
        )

    # 3) validate snapshot belongs here
    snap = db.get(Snapshot, body.snapshot_id)
    if not snap or snap.datasource_id != ds_id:
        raise HTTPException(400, "Invalid snapshot for this datasource")

    # 4) set & return
    ds.active_snapshot_id = body.snapshot_id
    db.commit()
    db.refresh(ds)
    return ds

@router.post(
    "/datasources/{ds_id}/active_snapshot/rows",
    summary="Append rows to the active snapshot of a root datasource",
)
def append_to_active_snapshot(
        ds_id: str,
        req: RowsInsertRequest,
        db: Session = Depends(get_db),
):
    # 1) load datasource
    ds = db.get(DataSource, ds_id)
    if not ds:
        raise HTTPException(404, "Datasource not found")

    # 2) only allow root datasources (no preprocess has this as child)
    has_parent = (
            db.query(Preprocess)
            .filter(Preprocess.datasource_child_id == ds_id)
            .first()
            is not None
    )
    if has_parent:
        raise HTTPException(400, "Can only append to a root datasource")

    # 3) must have an active snapshot
    snap_id = ds.active_snapshot_id
    if not snap_id:
        raise HTTPException(400, "No active snapshot set for this datasource")
    snap = db.get(Snapshot, snap_id)
    if not snap:
        raise HTTPException(500, "Active snapshot record not found")

    # 4) make sure file exists
    csv_path = snap.path
    if not os.path.exists(csv_path):
        raise HTTPException(500, "Snapshot file not found on disk")

    # 5) load schema from datasource.schema_json
    if not ds.schema_json:
        raise HTTPException(500, "Datasource has no schema on record")
    schema = json.loads(ds.schema_json)
    columns = [c["name"] for c in schema.get("columns", [])]
    if not columns:
        raise HTTPException(500, "Empty schema, cannot append")

    # 6) make sure the on-disk CSV ends with a newline
    try:
        # open in binary read/write so we can inspect the last byte
        with open(csv_path, "rb+") as f_check:
            f_check.seek(0, os.SEEK_END)
            if f_check.tell() > 0:
                f_check.seek(-1, os.SEEK_END)
                if f_check.read(1) != b"\n":
                    f_check.write(b"\n")
    except Exception as e:
        raise HTTPException(500, f"Could not ensure newline before append: {e}")

    # 7) now open in text-append mode and write rows
    try:
        with open(csv_path, mode="a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            for row in req.rows:
                missing = set(columns) - row.keys()
                extra   = set(row.keys()) - set(columns)
                if missing or extra:
                    raise HTTPException(
                        400,
                        f"Row keys must exactly match columns; missing={missing}, extra={extra}"
                    )
                writer.writerow(row)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Failed to append rows: {e}")

    return {"added": len(req.rows)}

@router.get(
    "/datasources/{ds_id}/snapshots/{snap_id}/summary/",
    response_model=SnapshotSummary,
    summary="Compute per-column summary over *all* rows of a snapshot"
)
def get_snapshot_summary(
        ds_id: str,
        snap_id: str,
        db: Session = Depends(get_db),
):
    # 1) load & validate snapshot
    snap = db.get(Snapshot, snap_id)
    if not snap or snap.datasource_id != ds_id:
        raise HTTPException(404, "Snapshot not found")

    # 2) read entire CSV
    try:
        df = pd.read_csv(snap.path)
    except Exception as e:
        raise HTTPException(500, f"Could not read snapshot: {e}")

    n = len(df)
    out: list[ColumnSummary] = []

    for col in df.columns:
        series = df[col]
        # missing = NaN or empty-string
        missing = int(series.isna().sum() + (series == "").sum())
        missing_pct = (missing / n * 100) if n > 0 else 0.0
        unique = int(series.dropna().nunique())

        # infer type
        if pd.api.types.is_numeric_dtype(series):
            col_type = "numeric"
            vals = series.dropna().astype(float)
            if not vals.empty:
                mean = vals.mean()
                std = vals.std()
                mn, mx = vals.min(), vals.max()
                stats = f"{mean:.2f}±{std:.2f} (range {mn:.2f}–{mx:.2f})"
            else:
                stats = ""
        elif pd.api.types.is_datetime64_any_dtype(series) or pd.to_datetime(series, errors="coerce").notna().all():
            col_type = "date"
            dates = pd.to_datetime(series, errors="coerce").dropna()
            if not dates.empty:
                mn = dates.min().strftime("%Y-%m-%d")
                mx = dates.max().strftime("%Y-%m-%d")
                stats = f"{mn}–{mx}"
            else:
                stats = ""
        else:
            col_type = "categorical"
            freq = series.dropna().value_counts()
            if not freq.empty:
                top, cnt = freq.index[0], int(freq.iloc[0])
                stats = f"{top} ({cnt/n*100:.1f}%)"
            else:
                stats = ""

        out.append(
            ColumnSummary(
                column=col,
                type=col_type,
                missing=missing,
                missing_pct=round(missing_pct, 1),
                unique=unique,
                stats=stats,
            )
        )

    return SnapshotSummary(summary=out)

@router.get(
    "/datasources/{ds_id}/snapshots/{snap_id}/pairwise_matrix_stream",
    summary="Stream pairwise matrix progressively (SSE via StreamingResponse)",
)
def pairwise_matrix_stream(
        ds_id: str,
        snap_id: str,
        cols: list[str] | None = Query(
            None,
            title="Columns to include",
            description="If absent, uses all numeric columns",
            style="form",
            explode=False,
        ),
        db: Session = Depends(get_db),
):
    # 1) load & validate snapshot
    snap = db.get(Snapshot, snap_id)
    if not snap or not os.path.exists(snap.path):
        raise HTTPException(404, "Snapshot not found")

    # 2) count total rows for progress
    with open(snap.path, "r") as f:
        total_rows = sum(1 for _ in f) - 1
    if total_rows <= 0:
        raise HTTPException(400, "Snapshot is empty")

    # 3) prep CSV iterator in chunks
    chunk_size = 5000
    reader = pd.read_csv(snap.path, chunksize=chunk_size)

    # 4) first chunk: pick columns
    try:
        first = next(reader)
    except StopIteration:
        raise HTTPException(400, "No data found")
    if cols:
        wanted = []
        for part in cols:
            for c in part.split(","):
                c = c.strip()
                if c in first.columns:
                    wanted.append(c)
        plot_cols = wanted or []
    else:
        plot_cols = first.select_dtypes(include=["number"]).columns.tolist()

    if not plot_cols:
        raise HTTPException(400, "No numeric columns to plot")

    # rewind by re-creating reader with only the chosen cols
    reader = pd.read_csv(snap.path, usecols=plot_cols, chunksize=chunk_size)

    def event_stream():
        accumulated = pd.DataFrame(columns=plot_cols)
        processed = 0

        for chunk in reader:
            # 5) accumulate rows
            accumulated = pd.concat([accumulated, chunk], ignore_index=True)
            processed += len(chunk)
            progress = min(processed / total_rows, 1.0)

            # 6) render dark‐grey background pairwise matrix
            n = len(plot_cols)
            plt.style.use("dark_background")
            fig, axes = plt.subplots(n, n, figsize=(2 * n, 2 * n), squeeze=False)
            fig.patch.set_facecolor("#2b2b2b")

            LABEL_FS = 12
            TICK_FS  = 8
            GRID_KW  = dict(color="#444444", linestyle="--", linewidth=0.5)

            for i, y in enumerate(plot_cols):
                for j, x in enumerate(plot_cols):
                    ax = axes[i][j]
                    ax.set_facecolor("#2b2b2b")
                    ax.grid(**GRID_KW)

                    if i == j:
                        ax.hist(accumulated[x].dropna(), bins=20, edgecolor="#333333", color="#00C49F")
                    else:
                        ax.scatter(accumulated[x], accumulated[y], s=5, alpha=0.6, color="#8884d8")

                    ax.tick_params(colors="white", labelsize=TICK_FS)

                    # only top row: x‐labels at top
                    if i == 0:
                        ax.xaxis.set_label_position("top")
                        ax.xaxis.tick_top()
                        ax.set_xlabel(x, fontsize=LABEL_FS, color="white")
                    else:
                        ax.set_xticks([])

                    # only first column: y‐labels on left
                    if j == 0:
                        ax.set_ylabel(y, fontsize=LABEL_FS, color="white")
                    else:
                        ax.set_yticks([])

            plt.tight_layout(pad=1.0)

            # 7) encode to base64 and stream as SSE
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor())
            plt.close(fig)
            buf.seek(0)
            img_b64 = base64.b64encode(buf.read()).decode()

            payload = json.dumps({"progress": progress, "image": img_b64})
            yield f"data: {payload}\n\n"

        # final done event
        yield "event: done\ndata: \n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
    )

def _load_snapshot_df(snapshot_id: str, db: Session) -> pd.DataFrame:
    snap = db.get(Snapshot, snapshot_id)
    if not snap:
        raise HTTPException(404, "Snapshot not found")
    try:
        return pd.read_csv(snap.path)
    except Exception as e:
        raise HTTPException(500, f"Failed to read CSV: {e}")

# --- 1) Histogram ---
# --- 1) Histogram ---
@router.get(
    "/datasources/{ds_id}/snapshots/{snap_id}/histogram.png",
    summary="Dark-themed histogram (PNG)",
)
def histogram_png(
        ds_id: str,
        snap_id: str,
        col: str = Query(..., description="Column to plot histogram for"),
        bins: int = Query(10, ge=1, le=100, description="Number of bins"),
        db: Session = Depends(get_db),
):
    logger.debug("Generating histogram for %s @ %s, bins=%d", col, snap_id, bins)
    df = _load_snapshot_df(snap_id, db)
    if col not in df.columns:
        raise HTTPException(400, f"Unknown column: {col}")

    # match pairwise-matrix dark theme
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor("#2b2b2b")
    ax.set_facecolor("#2b2b2b")

    # grid styling from matrix
    GRID_KW = dict(color="#444444", linestyle="--", linewidth=0.5)

    vals = df[col].dropna()
    ax.hist(vals, bins=bins, color="#00C49F", edgecolor="#333333")
    ax.set_title(f"Histogram of {col}", color="white", fontsize=14)
    ax.set_xlabel(col, color="white")
    ax.set_ylabel("Count", color="white")
    ax.grid(**GRID_KW)
    ax.tick_params(colors="white")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)

    logger.debug("Streaming histogram PNG (%d bins) for %s", bins, col)
    return StreamingResponse(buf, media_type="image/png")


# --- 2) Scatter plot ---
@router.get(
    "/datasources/{ds_id}/snapshots/{snap_id}/scatter.png",
    summary="Dark-themed scatter plot (PNG)",
)
def scatter_png(
        ds_id: str,
        snap_id: str,
        x: str = Query(..., description="X-axis column"),
        y: str = Query(..., description="Y-axis column"),
        db: Session = Depends(get_db),
):
    logger.debug("Generating scatter %s vs %s @ %s", x, y, snap_id)
    df = _load_snapshot_df(snap_id, db)
    for col in (x, y):
        if col not in df.columns:
            raise HTTPException(400, f"Unknown column: {col}")

    # reuse dark theme and facecolors from matrix & histogram
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor("#2b2b2b")
    ax.set_facecolor("#2b2b2b")

    # same grid style
    GRID_KW = dict(color="#444444", linestyle="--", linewidth=0.5)

    ax.scatter(df[x], df[y], s=10, alpha=0.6, color="#8884d8")
    ax.set_xlabel(x, color="white")
    ax.set_ylabel(y, color="white")
    ax.set_title(f"{y} vs {x}", color="white")
    ax.grid(**GRID_KW)
    ax.tick_params(colors="white")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)

    logger.debug("Streaming scatter PNG for %s vs %s", x, y)
    return StreamingResponse(buf, media_type="image/png")


# --- 3) Pie chart ---
@router.get(
    "/datasources/{ds_id}/snapshots/{snap_id}/pie.png",
    summary="Dark-themed pie chart (PNG)",
)
def pie_png(
        ds_id: str,
        snap_id: str,
        col: str = Query(..., description="Categorical column for pie"),
        db: Session = Depends(get_db),
):
    logger.debug("Generating pie chart for %s @ %s", col, snap_id)
    df = _load_snapshot_df(snap_id, db)
    if col not in df.columns:
        raise HTTPException(400, f"Unknown column: {col}")

    counts = df[col].fillna("NULL").value_counts()
    labels = counts.index.tolist()
    sizes = counts.values.tolist()
    colors = plt.cm.tab20.colors  # cycle through 20 distinct colors

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6, 6), facecolor="#2b2b2b")
    ax.pie(
        sizes,
        labels=labels,
        colors=colors[: len(labels)],
        autopct="%1.1f%%",
        textprops={"color": "white"},
        wedgeprops={"edgecolor": "#2b2b2b"},
    )
    ax.set_title(f"Distribution of {col}", color="white")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


# --- 4) Line chart ---
@router.get(
    "/datasources/{ds_id}/snapshots/{snap_id}/line.png",
    summary="Dark-themed line chart (PNG)",
)
def line_png(
        ds_id: str,
        snap_id: str,
        date_col: str = Query(..., description="Date column"),
        value_col: str = Query(..., description="Numeric column"),
        granularity: str = Query(
            "day", regex="^(day|week|month)$", description="day|week|month"
        ),
        db: Session = Depends(get_db),
):
    logger.debug(
        "Generating line chart %s over %s @ %s (granularity=%s)",
        value_col,
        date_col,
        snap_id,
        granularity,
    )
    df = _load_snapshot_df(snap_id, db)
    for col in (date_col, value_col):
        if col not in df.columns:
            raise HTTPException(400, f"Unknown column: {col}")
    df = df[[date_col, value_col]].dropna()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    # group by granularity
    if granularity == "week":
        df["group"] = df[date_col].dt.to_period("W").astype(str)
    elif granularity == "month":
        df["group"] = df[date_col].dt.to_period("M").astype(str)
    else:  # day
        df["group"] = df[date_col].dt.date.astype(str)

    grouped = df.groupby("group")[value_col].sum().reset_index()
    x = grouped["group"].tolist()
    y = grouped[value_col].tolist()

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6, 4), facecolor="#2b2b2b")
    ax.plot(x, y, marker="o", color="#f03e3e")
    ax.set_xlabel("Time", color="white")
    ax.set_ylabel(value_col, color="white")
    ax.set_title(f"{value_col} over time ({granularity})", color="white")
    ax.grid(color="#444444", linestyle="--", linewidth=0.5)
    ax.tick_params(colors="white", rotation=45)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


# --- 5) Pandas Profiling Report ---
from fastapi.responses import HTMLResponse

@router.get(
    "/datasources/{ds_id}/snapshots/{snap_id}/profile_report/",
    summary="Full pandas-profiling (ydata-profiling) report as HTML",
    response_class=HTMLResponse
)
def profile_report(
        ds_id: str,
        snap_id: str,
        db: Session = Depends(get_db),
):
    try:
        df = _load_snapshot_df(snap_id, db)
        profile = ydata_profiling.ProfileReport(df, title="Pandas Profiling Report", explorative=True)
        html = profile.to_html()

        # Add dark CSS
        dark_css = """
<style>
html, body {
  background: #181A1B !important;
}
.profile-report,
.profile-report .container,
.profile-report .container-fluid {
  background: #181A1B !important;
  border: none !important;
  box-shadow: none !important;
}
.bg-body-tertiary {
  --bs-bg-opacity: 1;
  background-color: #23272C !important;
}
.profile-report .row:first-child {
  margin-top: 0 !important;
  padding-top: 12px !important;
  background: #23272C !important;
  border-radius: 10px !important;
  border: none !important;
}
.profile-report .row {
  background: transparent !important;
  border: none !important;
}
.profile-report [style*="background: white"],
.profile-report [style*="background-color: white"] {
  background: #181A1B !important;
  background-color: #181A1B !important;
}
.profile-report [style*="border-color: white"] {
  border-color: #23272C !important;
}

.profile-report .alert {
    background: #353945 !important;
    color: #FFC857 !important;
    border-left: 5px solid #FFC857;
}
.h1 {
    color: #000000;
}
.table, .dataframe, table {
    background: #181A1B !important;
    color: #F2F3F7 !important;
    border-color: #444 !important;
}
th, td {
    background: #23272C !important;
    color: #F2F3F7 !important;
    border-color: #3C4043 !important;
}
th {
    font-weight: 700 !important;
    color: #90CAF9 !important;
}

tr:nth-child(even) td {
    background: #1A1C1E !important;
}
tr:hover td {
    background: #222327 !important;
}

.progress-bar, .progress {
    background: #2C333B !important;
}
.progress-bar {
    background-image: none !important;
    background-color: #4FC3F7 !important;
}

input, select, textarea, button {
    background: #23272C !important;
    color: #F2F3F7 !important;
    border: 1px solid #444 !important;
}

code, pre {
    background: #181A1B !important;
    color: #FFC857 !important;
    border-radius: 6px;
    padding: 2px 6px;
}

hr {
    border-top: 1px solid #333 !important;
}

img, svg {
    filter: brightness(0.85) contrast(1.08);
}

::-webkit-scrollbar {
    width: 8px;
    background: #1A1C1E;
}
::-webkit-scrollbar-thumb {
    background: #353945;
    border-radius: 4px;
}
</style>
"""
        # Insert the CSS right after the <head> tag
        #html = html.replace('<head>', '<head>' + dark_css)

        return HTMLResponse(html)
    except ImportError:
        raise HTTPException(500, "ydata-profiling is not installed. Run `pip install ydata-profiling`.")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Fehler beim Profiling: {e}")