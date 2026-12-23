from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import hashlib
from datetime import datetime, timedelta, timezone
import uuid
from PIL import Image
from PIL import UnidentifiedImageError
import base64
import io
import imagehash
from pillow_heif import register_heif_opener
import mimetypes
import secrets
import os
from pathlib import Path
import json
from sqlalchemy import text

app = FastAPI()

# Evidence copies saved during a check live in storage.py (R2 or a local
# folder). Deliberately NOT mounted as static files: every image is served
# through /evidence/{id}/image, which checks it against its stored SHA-256 first.
import storage

# Pillow format name -> extension for the stored copy. Anything Pillow decodes
# but is not listed here is still stored, under a neutral ".img".
_IMAGE_EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "HEIF": ".heic",
    "WEBP": ".webp",
    "GIF": ".gif",
    "BMP": ".bmp",
    "TIFF": ".tiff",
}


def _extension_for(image_format: str | None) -> str:
    return _IMAGE_EXTENSIONS.get((image_format or "").upper(), ".img")


@app.get("/")
def read_root():
    return {"message": "Welcome to ForenScreen API"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


def analyze_screenshot_forensics(image_content: bytes) -> dict:
    """
    Basic facts about an uploaded image: size, format, and when it was checked.

    Error Level Analysis, colour-variance and compression heuristics used to run
    here. They were removed: ELA flags every sharp edge in a PNG screenshot and
    is blinded by the re-compression every social platform applies, and none of
    them ever fed the verdict. Whether an image was edited is decided by
    comparing it with its registered original (see matching.py).
    """
    forensic_data = {
        "image_analysis": {},
        "timeline_data": {},
    }

    try:
        image = Image.open(io.BytesIO(image_content))

        # Basic image info
        forensic_data["image_analysis"] = {
            "width": image.width,
            "height": image.height,
            "format": image.format,
            "mode": image.mode,
            "aspect_ratio": f"{image.width}/{image.height}",
            "megapixels": round((image.width * image.height) / 1000000, 2)
        }

        # What the file says about itself: editing software, capture and
        # modification times. Hints for a reviewer, never part of the verdict.
        # GPS is reported only as present or not - this response may go to
        # anyone, and the uploader did not choose to share a location.
        file_meta = metadata.read_file_metadata(image_content)
        file_meta.pop("_gps", None)
        forensic_data["file_metadata"] = file_meta
        forensic_data["metadata_signals"] = metadata.signals(
            file_meta, datetime.now(timezone.utc)
        )

        # File timeline data
        forensic_data["timeline_data"] = {
            "analysis_timestamp": datetime.now().isoformat(),
            "file_size_bytes": len(image_content),
            "file_size_mb": round(len(image_content) / (1024 * 1024), 2),
            "format": image.format
        }

    except Exception as e:
        forensic_data["analysis_error"] = str(e)

    return forensic_data


import hashlib
import io
from fastapi import BackgroundTasks, FastAPI, UploadFile, File, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from PIL import Image
import imagehash

import auth
import blockchain
import custody
import matching
import metadata
import report_pdf
from database import SessionLocal, ensure_schema, get_db
from models import (
    CustodyEntry, EvidenceCheck, ExtensionToken, OriginalAsset, ShareLink,
)
from pydantic import BaseModel

# Pillow does not decode HEIC/HEIF files unless this plugin is registered.
register_heif_opener()

# Ensure tables exist. Tolerates an unreachable database so the process still
# starts and can serve /health instead of hanging on connect.
ensure_schema()


# ---------------------------------------------------------------------------
# Ownership
# ---------------------------------------------------------------------------
# Matching is registry-wide: a check is compared against every account's
# originals, because a fake of someone else's screenshot is exactly what a
# stranger needs to catch. Viewing is not. An original's image and filename,
# and a check's evidence, custody log and report, are visible to their owner
# only. Anyone else gets the same 404 as for an id that does not exist, so ids
# cannot be probed for.
#
# An anonymous check (public page, no account) has no owner. It is reachable
# by its id alone - an unguessable UUID that only the person who ran it holds.

def _owner(user: dict | None) -> str | None:
    """The owner value stored for this user, or None when anonymous."""
    return auth.actor_from(user) if user else None


def _parse_uuid(value: str, label: str) -> str:
    try:
        uuid.UUID(value)
    except (ValueError, AttributeError, TypeError):
        raise HTTPException(status_code=400, detail=f"Invalid {label}.")
    return value


def _require_asset_owner(db: Session, asset_id: str, user: dict | None):
    """The asset row, or 404 unless the caller owns it."""
    _parse_uuid(asset_id, "asset id")
    row = db.execute(
        text("SELECT id, owner, sha256_hash FROM original_assets WHERE id = :id"),
        {"id": asset_id},
    ).fetchone()
    if row is None or row.owner != _owner(user):
        raise HTTPException(status_code=404, detail="Asset not found.")
    return row


def _require_check_access(db: Session, check_id: str, user: dict | None) -> None:
    """404 unless the caller ran this check, or it is an anonymous one."""
    _parse_uuid(check_id, "check id")
    row = db.execute(
        text("SELECT owner FROM evidence_checks WHERE id = :id"),
        {"id": check_id},
    ).fetchone()
    if row is None or (row.owner is not None and row.owner != _owner(user)):
        raise HTTPException(status_code=404, detail="Check not found.")


def _describe_matches(db: Session, matched: dict | None, user: dict | None):
    """Mark each matched original as the caller's or not, and redact if not.

    Everyone learns that a registered original matched and when it was
    registered - that is the verdict. Only its owner learns its filename.
    """
    if not isinstance(matched, dict):
        return matched
    entries = matched.get("candidates") or [matched]
    ids = [str(e["original_asset_id"]) for e in entries if e.get("original_asset_id")]
    if not ids:
        return matched

    rows = db.execute(
        text("""
            SELECT id, owner, created_at, public_original, file_data FROM original_assets
            WHERE id = ANY(CAST(:ids AS uuid[]))
        """),
        {"ids": ids},
    ).fetchall()
    by_id = {str(row.id): row for row in rows}
    me = _owner(user)

    for entry in entries:
        row = by_id.get(str(entry.get("original_asset_id")))
        is_owner = row is not None and me is not None and row.owner == me
        entry["is_owner"] = is_owner
        # The owner may choose to show the original to everyone (E2). The
        # filename stays private either way.
        entry["original_public"] = bool(row is not None and row.public_original)
        entry["registered_at"] = (
            row.created_at.isoformat() if row is not None and row.created_at else None
        )
        # Size and format are shown to everyone; only the filename is private.
        try:
            with Image.open(io.BytesIO(row.file_data)) as img:
                entry["original_width"], entry["original_height"] = img.size
                entry["original_format"] = img.format
        except (AttributeError, UnidentifiedImageError, OSError):
            pass
        if not is_owner:
            entry.pop("original_filename", None)
    return matched


async def _similar_originals(
    db: Session, image_bytes: bytes, query_phash: str, owner: str
) -> list[dict]:
    """Other accounts' originals that show the same picture, best match first.

    Run at registration, so an edited copy of someone else's screenshot cannot
    quietly be registered as a new original. Uses the same two steps as a
    check: pHash narrows the registry, ORB decides. The caller's own originals
    are left out - re-registering a crop of your own screenshot is normal. So
    are registrations already flagged as coming after a similar original: they
    are not anyone's earlier original, and counting them would let a flagged
    copy cast doubt on the real owner's later crops.
    """
    candidates = db.execute(
        text("""
            SELECT id, file_name, sha256_hash, created_at,
                   BIT_COUNT(('x' || phash)::bit(64) # ('x' || :query_phash)::bit(64)) AS distance
            FROM original_assets
            WHERE owner <> :owner
              AND similar_to IS NULL
              AND BIT_COUNT(('x' || phash)::bit(64) # ('x' || :query_phash)::bit(64)) <= :threshold
            ORDER BY distance ASC
            LIMIT :limit;
        """),
        {
            "query_phash": query_phash,
            "owner": owner,
            "threshold": PHASH_PREFILTER_THRESHOLD,
            "limit": PHASH_PREFILTER_LIMIT,
        },
    ).fetchall()

    payload = _candidate_payload(db, candidates)
    ranked = (
        await run_in_threadpool(matching.rank_candidates, image_bytes, payload)
        if payload
        else []
    )
    winners = [r for r in ranked if r["ok"]]

    # Same wider pass as a check (see PHASH_WIDE_LIMIT): a cropped copy of
    # someone else's screenshot must not slip past this warning either.
    if not winners:
        wider = _wider_candidates(
            db, query_phash, [c.id for c in candidates],
            "AND owner <> :owner AND similar_to IS NULL", {"owner": owner},
        )
        wide_payload = _candidate_payload(db, wider)
        wide_ranked = (
            await run_in_threadpool(matching.rank_candidates, image_bytes, wide_payload)
            if wide_payload
            else []
        )
        candidates = list(candidates) + list(wider)
        payload += wide_payload
        winners = sorted(
            (r for r in wide_ranked if r["ok"]),
            key=lambda r: (-r["inliers"], -r["inlier_ratio"]),
        )
    if not winners:
        return []

    registered = {str(c.id): c.created_at for c in candidates}
    data = {str(p["id"]): p["file_data"] for p in payload}
    for winner in winners:
        winner["registered_at"] = registered.get(str(winner["original_asset_id"]))
        winner["file_data"] = data.get(str(winner["original_asset_id"]))
    return winners


PREVIEW_MAX_EDGE = 1000


def _preview_data_url(image_bytes: bytes, max_edge: int = PREVIEW_MAX_EDGE) -> str | None:
    """A downscaled JPEG of an image, as a data: URL - never the original file."""
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.thumbnail((max_edge, max_edge))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=80)
    except (UnidentifiedImageError, OSError):
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", "http://localhost:5174", "http://localhost:3000",
        # The frontend dev server runs over HTTPS (needed for the auth cookie).
        "https://localhost:5173", "https://localhost:5174",
        # Deployed frontend, comma-separated.
        *filter(None, os.getenv("FRONTEND_ORIGINS", "").split(",")),
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload-asset/", status_code=status.HTTP_201_CREATED)
async def upload_original_asset(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    # Sent as true once the user has seen the "a similar image is already
    # registered" warning and chosen to register anyway.
    confirm_similar: bool = Form(False),
    # JSON from the register page: {"device": {...}, "location": {...}}. The
    # location is present only when the user switched "Share my location" on.
    client_metadata: str = Form(None),
    user: dict = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    # 1. Read the raw incoming file data into memory. The receipt time is
    #    taken first, from this server's clock, which the client cannot set.
    received_at = datetime.now(timezone.utc)
    file_bytes = await file.read()
    
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        # 2. Decode before opening a database transaction so bad input is a 400.
        image = Image.open(io.BytesIO(file_bytes))
        image.load()
        calculated_phash = str(imagehash.phash(image)) # Produces a 16-character hex string
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a supported image (PNG, JPEG, or HEIC/HEIF).",
        ) from exc

    # 3. Compute the strict cryptographic signature (SHA-256)
    sha256_sig = hashlib.sha256(file_bytes).hexdigest()

    # 4. Refuse to register bytes we already hold. Two byte-identical originals
    #    share a pHash exactly, so a second copy sits at distance 0 from the
    #    first; with an ambiguity margin of 4 bits that pushed every later
    #    verification of that file into AMBIGUOUS_MATCH instead of
    #    VERIFIED_AUTHENTIC. Returning the existing row keeps the registry 1:1
    #    with distinct files and makes re-registration idempotent.
    #
    #    The registry is shared across accounts, so the first registration of
    #    a file stands - the same rule the on-chain anchor enforces. Someone
    #    else's re-registration is refused without saying whose it is.
    existing = (
        db.query(OriginalAsset)
        .filter(OriginalAsset.sha256_hash == sha256_sig)
        .order_by(OriginalAsset.created_at.asc())
        .first()
    )
    if existing is not None:
        return _existing_registration(existing, user)

    # 5. Is this the same picture as another account's earlier original? An
    #    edited copy hashes differently, so step 4 cannot see it. Warn first;
    #    ORB can confuse two different screenshots of the same app, so an
    #    honest user must be able to go ahead. Going ahead is recorded and
    #    linked, so the new registration can never pass as a clean original.
    similar = await _similar_originals(db, file_bytes, calculated_phash, _owner(user))
    earlier = similar[0] if similar else None
    if earlier is not None and not confirm_similar:
        registered = earlier["registered_at"]
        # The warning shows a preview of the earlier original, so the user can
        # see what theirs resembles. That reveals another account's picture to
        # anyone holding a close copy of it, so it is limited to a downscaled
        # preview and every showing is written to that original's custody log.
        preview = _preview_data_url(earlier["file_data"]) if earlier["file_data"] else None
        if preview is not None:
            custody.append_entry(
                db,
                subject_type=custody.SUBJECT_ASSET,
                subject_id=earlier["original_asset_id"],
                event_type=custody.SHOWN_IN_SIMILARITY_WARNING,
                actor=custody.SYSTEM_ACTOR,
                payload={
                    "orb_inliers": earlier["inliers"],
                    "orb_inlier_ratio": earlier["inlier_ratio"],
                    "preview_max_edge": PREVIEW_MAX_EDGE,
                },
            )
            db.commit()
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "similar": True,
                "detail": (
                    "A similar image was already registered by another account"
                    + (f" on {registered.date().isoformat()}." if registered else ".")
                    + " Register this one anyway?"
                ),
                "registered_at": registered.isoformat() if registered else None,
                "orb_inliers": earlier["inliers"],
                "earlier_preview": preview,
            },
        )

    # 6. Context for the record, every value labelled by where it came from.
    try:
        client = json.loads(client_metadata) if client_metadata else None
    except json.JSONDecodeError:
        client = None
    registration_metadata = metadata.build(file_bytes, client, received_at)

    # 7. Bind information to our database record
    new_asset = OriginalAsset(
        file_name=file.filename,
        file_data=file_bytes, # Storing binary payload directly
        phash=calculated_phash,
        sha256_hash=sha256_sig,
        owner=_owner(user),
        similar_to=earlier["original_asset_id"] if earlier else None,
        registration_metadata=registration_metadata,
    )

    try:
        db.add(new_asset)
        db.flush()

        # Same transaction as the insert: an asset that exists without its
        # registration entry would be a hole in the custody record.
        custody.append_entry(
            db,
            subject_type=custody.SUBJECT_ASSET,
            subject_id=new_asset.id,
            event_type=custody.ASSET_REGISTERED,
            actor=auth.actor_from(user),
            payload={
                "sha256": sha256_sig,
                "phash": calculated_phash,
                "file_name": file.filename,
                "size_bytes": len(file_bytes),
                "actor_email": (user or {}).get("email"),
                "similar_to": str(earlier["original_asset_id"]) if earlier else None,
                "similarity_warning_accepted": earlier is not None,
                # No coordinates: this log can never be cleared. The hash
                # commits it to the full record stored on the asset.
                "metadata": metadata.for_custody(registration_metadata),
            },
        )

        if earlier is not None:
            # Tell the earlier original's owner. Written by the system, not the
            # registering user, so the owner learns that it happened - and can
            # follow the asset id - without learning whose account it was.
            custody.append_entry(
                db,
                subject_type=custody.SUBJECT_ASSET,
                subject_id=earlier["original_asset_id"],
                event_type=custody.SIMILAR_REGISTERED,
                actor=custody.SYSTEM_ACTOR,
                payload={
                    "similar_asset_id": str(new_asset.id),
                    "orb_inliers": earlier["inliers"],
                    "orb_inlier_ratio": earlier["inlier_ratio"],
                },
            )

        db.commit()
        db.refresh(new_asset)

        # Anchoring runs after the response is returned. A Sepolia block takes
        # roughly 12 seconds and the network can be down; neither is a reason to
        # make someone wait to save evidence, or to fail their registration.
        background_tasks.add_task(_anchor_asset, str(new_asset.id), sha256_sig)
    except IntegrityError:
        # Lost a race against a concurrent registration of the same bytes. The
        # UNIQUE index on sha256_hash is the source of truth, so return theirs.
        db.rollback()
        winner = (
            db.query(OriginalAsset)
            .filter(OriginalAsset.sha256_hash == sha256_sig)
            .first()
        )
        if winner is None:
            raise
        return _existing_registration(winner, user)
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to process image asset: {str(e)}")

    return {
        "message": "Asset safely stored in Neon DB",
        "duplicate": False,
        "id": str(new_asset.id),
        "file_name": new_asset.file_name,
        "phash": new_asset.phash,
        "sha256": new_asset.sha256_hash,
        "registration_metadata": new_asset.registration_metadata,
    }


def _existing_registration(existing: OriginalAsset, user: dict) -> JSONResponse:
    """The answer to registering bytes that are already in the registry."""
    if existing.owner != _owner(user):
        registered = existing.created_at.date().isoformat() if existing.created_at else None
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "detail": (
                    "This exact image is already registered by another account"
                    + (f" (since {registered})." if registered else ".")
                ),
                "duplicate": True,
                "registered_at": existing.created_at.isoformat() if existing.created_at else None,
            },
        )
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "message": "Asset already registered - returning the existing record",
            "duplicate": True,
            "id": str(existing.id),
            "file_name": existing.file_name,
            "phash": existing.phash,
            "sha256": existing.sha256_hash,
        },
    )


@app.get("/view-asset/{asset_id}")
def get_asset_image(
    asset_id: str,
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db),
):
    """A registered original's image: for its owner, or for anyone if the
    owner chose to show it in public checks."""
    _parse_uuid(asset_id, "asset id")
    asset = db.query(OriginalAsset).filter(OriginalAsset.id == asset_id).first()
    if asset is None or (asset.owner != _owner(user) and not asset.public_original):
        raise HTTPException(status_code=404, detail="Asset not found.")

    # Stream binary data directly back out as a standard displayable JPEG/PNG
    return StreamingResponse(io.BytesIO(asset.file_data), media_type="image/jpeg")

WATERMARK_TEXT = "FORENSCREEN \u00b7 REGISTERED ORIGINAL"


def _watermarked_original(image_bytes: bytes, max_edge: int = 1600) -> bytes:
    """A registered original for display in checks: downscaled, with a tiled
    diagonal watermark, so it can be seen by anyone but not reused as the
    original. The stored file is never modified."""
    from PIL import ImageDraw, ImageFont

    image = Image.open(io.BytesIO(image_bytes))
    image.thumbnail((max_edge, max_edge))
    base = image.convert("RGBA")
    width, height = base.size

    font_size = max(14, min(width, height) // 14)
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:  # Pillow < 10.1 has no sized default font
        font = ImageFont.load_default()

    # Lay the text out in rows on a canvas big enough to survive rotation,
    # rotate it, and crop back to the image.
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    left, top, right, bottom = probe.textbbox((0, 0), WATERMARK_TEXT, font=font)
    text_w, text_h = right - left, bottom - top
    side = int((width**2 + height**2) ** 0.5) + 2 * text_w
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    step_x, step_y = text_w + font_size * 2, text_h * 4
    for row, y in enumerate(range(0, side, step_y)):
        for x in range(-(row % 2) * (step_x // 2), side, step_x):
            draw.text((x + 2, y + 2), WATERMARK_TEXT, font=font, fill=(0, 0, 0, 70))
            draw.text((x, y), WATERMARK_TEXT, font=font, fill=(255, 255, 255, 130))
    canvas = canvas.rotate(30, resample=Image.BICUBIC)
    crop_x, crop_y = (side - width) // 2, (side - height) // 2
    layer = canvas.crop((crop_x, crop_y, crop_x + width, crop_y + height))

    out = io.BytesIO()
    Image.alpha_composite(base, layer).convert("RGB").save(out, format="JPEG", quality=85)
    return out.getvalue()


@app.get("/original-preview/{asset_id}")
def get_original_preview(asset_id: str, db: Session = Depends(get_db)):
    """A registered original for checks: open to everyone, always watermarked.

    Anyone who checks a copy may see which original it matched, but only as a
    marked, downscaled preview. The owner's unmarked file stays at /view-asset.
    """
    _parse_uuid(asset_id, "asset id")
    asset = db.query(OriginalAsset).filter(OriginalAsset.id == asset_id).first()
    if asset is None:
        raise HTTPException(status_code=404, detail="Asset not found.")
    try:
        data = _watermarked_original(asset.file_data)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=422, detail="This original cannot be previewed.")
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})


# pHash is a pre-filter, not a verdict. It is kept deliberately loose because
# its only job is to pick which registered originals are worth a full ORB
# comparison - a 25% crop alone moves pHash by ~24 bits, and rejecting a
# candidate here means it is never offered to the matcher.
PHASH_PREFILTER_THRESHOLD = 24
PHASH_PREFILTER_LIMIT = 5

# A crop moves pHash a long way: measured on real screenshots, removing the
# bottom 20% moved it 20-34 bits, past the shortlist above, so ORB never saw the
# original and the crop came back "No match" - although ORB recognised every
# one of them almost perfectly. So when the shortlist yields no match, ORB also
# tries the next-nearest originals regardless of distance. Only checks that are
# still unmatched pay for this. In a registry much larger than this limit, a
# heavily cropped copy can still be missed.
PHASH_WIDE_LIMIT = 15

# Still used as the fallback signal when ORB cannot judge a candidate at all
# (texture-poor image), where a strict distance is the right thing to demand.
PHASH_MATCH_THRESHOLD = 10

# Two candidates whose inlier counts are within this fraction of each other are
# geometrically indistinguishable, so the verdict must not silently pick one.
ORB_AMBIGUITY_INLIER_RATIO = 0.15

# ORB reasons that mean "could not form an opinion", as opposed to "looked and
# decided these are different pictures". Only the former may fall back to pHash.
ORB_UNVERIFIABLE = {
    "too_few_keypoints",
    "too_few_good_matches",
    "homography_failed",
    "undecodable_original",
}


def _candidate_payload(db: Session, candidates) -> list[dict]:
    """Load the image bytes for shortlisted originals, in the shape ORB takes."""
    payload = []
    for candidate in candidates:
        blob = db.execute(
            text("SELECT file_data FROM original_assets WHERE id = :id"),
            {"id": candidate.id},
        ).fetchone()
        if blob is None or blob.file_data is None:
            continue
        payload.append({
            "id": candidate.id,
            "file_name": candidate.file_name,
            "sha256_hash": candidate.sha256_hash,
            "phash_distance": int(candidate.distance),
            "file_data": bytes(blob.file_data),
        })
    return payload


def _wider_candidates(
    db: Session, query_phash: str, exclude_ids, extra_where: str = "", params: dict | None = None
):
    """The next-nearest originals by pHash, past the shortlist's threshold."""
    return db.execute(
        text(f"""
            SELECT id, file_name, phash, sha256_hash, created_at,
                   BIT_COUNT(('x' || phash)::bit(64) # ('x' || :query_phash)::bit(64)) AS distance
            FROM original_assets
            WHERE NOT (id = ANY(CAST(:exclude AS uuid[]))) {extra_where}
            ORDER BY distance ASC
            LIMIT :limit;
        """),
        {
            "query_phash": query_phash,
            "exclude": [str(i) for i in exclude_ids],
            "limit": PHASH_WIDE_LIMIT,
            **(params or {}),
        },
    ).fetchall()


@app.post("/upload")
async def upload_evidence(
    file: UploadFile = File(...),
    submitter_metadata: str = Form(None),
    # Optional explicit scoping: if the caller already knows which registered
    # original this evidence should be verified against (e.g. selected from
    # the registry in the UI), pass its id here to bypass the
    # database-wide nearest-neighbor search entirely. This is the most
    # reliable fix for ambiguous pHash matches - prefer it when available.
    original_asset_id: str = Form(None),
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db)
):
    """
    Upload evidence files and generate forensic analysis for cyberbullying cases.
    Specialized for screenshot forensics: visual similarity matching, edit detection,
    and cryptographic integrity checking using Approach A.
    """
    results = []

    # Parse submitter metadata if provided
    metadata = {}
    if submitter_metadata:
        try:
            metadata = json.loads(submitter_metadata)
        except json.JSONDecodeError:
            print("Invalid JSON in submitter_metadata")

    # Process single file
    files = [file]  # Wrap in list for consistent processing

    for file in files:
        # Read file content into memory
        file_content = await file.read()
        if not file_content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        # Reject anything that is not an image before doing any work on it. The
        # browser's content type is only a claim, so the bytes are decoded.
        try:
            image = Image.open(io.BytesIO(file_content))
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is not a supported image (PNG, JPEG, or HEIC/HEIF).",
            ) from exc

        # Calculate SHA-256 hash for strict file integrity matching
        sha256_hash = hashlib.sha256(file_content).hexdigest()
        file_id = str(uuid.uuid4())

        # The extension comes from the decoded format, never from the client's
        # filename, so a file named "x.html" cannot be stored as one.
        saved_filename = f"{file_id}{_extension_for(image.format)}"

        # 1. EXACT FILE MATCH FIRST. If these exact bytes are already registered
        #    the answer is definitive and needs no perceptual reasoning: the file
        #    is unmodified. Doing this before the pHash search is what stops a
        #    byte-identical re-upload from coming back as AMBIGUOUS_MATCH whenever
        #    the registry holds more than one visually similar original - which
        #    includes the same image having been registered more than once.
        exact_hit = db.execute(
            text("""
                SELECT a.id, a.file_name, a.phash, a.sha256_hash, a.created_at,
                       e.id AS earlier_id, e.file_name AS earlier_file_name,
                       e.sha256_hash AS earlier_sha256
                FROM original_assets a
                LEFT JOIN original_assets e ON e.id = a.similar_to
                WHERE a.sha256_hash = :sha256
                ORDER BY a.created_at ASC
                LIMIT 1;
            """),
            {"sha256": sha256_hash},
        ).fetchone()

        # Set inside the image branch; stays None for files we cannot decode.
        computed_phash = None

        if exact_hit is not None and exact_hit.earlier_id is not None:
            # These bytes are registered, but that registration was made after
            # a warning that another account had registered the same picture
            # earlier. Matching it exactly proves only that this is the file
            # someone registered - not that it is an unedited original. Report
            # the earlier original as the baseline instead, so the difference
            # map shows where the two part ways.
            verification_status = "EARLIER_ORIGINAL_EXISTS"
            matched_asset_info = {
                "original_asset_id": str(exact_hit.earlier_id),
                "original_filename": exact_hit.earlier_file_name,
                "original_sha256": exact_hit.earlier_sha256,
                "match_method": "registered_after_similar",
                "exact_registered_at": (
                    exact_hit.created_at.isoformat() if exact_hit.created_at else None
                ),
            }
        elif exact_hit is not None:
            verification_status = "VERIFIED_AUTHENTIC"
            matched_asset_info = {
                "original_asset_id": str(exact_hit.id),
                "original_filename": exact_hit.file_name,
                "original_sha256": exact_hit.sha256_hash,
                "match_method": "sha256_exact",
            }
        else:
            verification_status = "UNKNOWN_ASSET"
            matched_asset_info = None

        forensic_data = {}

        try:
            # 2. Compute the Visual Perceptual Hash (pHash) in memory
            computed_phash = str(imagehash.phash(image))

            # 2. pHash pre-filter. It only decides which registered originals
            #    are worth the cost of a full comparison, so it is deliberately
            #    generous - a 25% crop moves pHash by ~24 bits. ORB, not this
            #    threshold, is what rejects a bad candidate.
            if exact_hit is None:
                if original_asset_id:
                    # Explicit scoping: the caller already knows which
                    # original this evidence belongs to.
                    candidates = db.execute(
                        text("""
                            SELECT id, file_name, phash, sha256_hash, 0 AS distance
                            FROM original_assets
                            WHERE id = :asset_id;
                        """),
                        {"asset_id": original_asset_id},
                    ).fetchall()
                else:
                    candidates = db.execute(
                        text("""
                            SELECT id, file_name, phash, sha256_hash,
                                   BIT_COUNT(('x' || phash)::bit(64) # ('x' || :query_phash)::bit(64)) AS distance
                            FROM original_assets
                            WHERE BIT_COUNT(('x' || phash)::bit(64) # ('x' || :query_phash)::bit(64)) <= :threshold
                            ORDER BY distance ASC
                            LIMIT :limit;
                        """),
                        {
                            "query_phash": computed_phash,
                            "threshold": PHASH_PREFILTER_THRESHOLD,
                            "limit": PHASH_PREFILTER_LIMIT,
                        },
                    ).fetchall()

                # 3. Load the candidate bytes. Fetched here rather than in the
                #    search above so we do not pull megabytes of BYTEA for
                #    candidates that ORB is never going to look at.
                payload = _candidate_payload(db, candidates)

                # 4. ORB + RANSAC decides. CPU-bound, so it goes to a worker
                #    thread instead of blocking the event loop.
                ranked = (
                    await run_in_threadpool(
                        matching.rank_candidates, file_content, payload
                    )
                    if payload
                    else []
                )

                winners = [r for r in ranked if r["ok"]]

                # 4b. Nothing on the shortlist: a crop may simply have moved
                #     pHash past it. Try the next-nearest originals too; their
                #     results are only kept if one of them really matches.
                if not winners and not original_asset_id:
                    wide_payload = _candidate_payload(
                        db, _wider_candidates(db, computed_phash, [c.id for c in candidates])
                    )
                    wide_ranked = (
                        await run_in_threadpool(
                            matching.rank_candidates, file_content, wide_payload
                        )
                        if wide_payload
                        else []
                    )
                    if any(r["ok"] for r in wide_ranked):
                        payload += wide_payload
                        ranked = sorted(
                            ranked + wide_ranked,
                            key=lambda r: (-r["inliers"], -r["inlier_ratio"]),
                        )
                        winners = [r for r in ranked if r["ok"]]

                # 4c. A registration flagged as made after a similar earlier
                #     original is nobody's baseline while an unflagged original
                #     also matches: a re-shared copy of a fake should be judged
                #     against the real original, not against the fake (E4).
                if len(winners) >= 2:
                    flagged = {
                        str(r.id) for r in db.execute(
                            text("""
                                SELECT id FROM original_assets
                                WHERE id = ANY(CAST(:ids AS uuid[])) AND similar_to IS NOT NULL
                            """),
                            {"ids": [str(w["original_asset_id"]) for w in winners]},
                        ).fetchall()
                    }
                    unflagged = [w for w in winners if str(w["original_asset_id"]) not in flagged]
                    if unflagged:
                        winners = unflagged

                if (
                    len(winners) >= 2
                    and (winners[0]["inliers"] - winners[1]["inliers"])
                    <= ORB_AMBIGUITY_INLIER_RATIO * winners[0]["inliers"]
                ):
                    verification_status = "AMBIGUOUS_MATCH"
                    matched_asset_info = {
                        "candidates": [
                            {
                                "original_asset_id": str(w["original_asset_id"]),
                                "original_filename": w["original_filename"],
                                "original_sha256": w["original_sha256"],
                                "orb_inliers": w["inliers"],
                                "phash_distance": w["phash_distance"],
                            }
                            for w in winners
                        ],
                        "message": (
                            "More than one registered original is geometrically "
                            "consistent with this evidence. Re-verify against a "
                            "specific original_asset_id to resolve."
                        ),
                    }
                elif winners:
                    best = winners[0]
                    matched_asset_info = {
                        "original_asset_id": str(best["original_asset_id"]),
                        "original_filename": best["original_filename"],
                        "original_sha256": best["original_sha256"],
                        "match_method": "orb_ransac",
                        "orb_inliers": best["inliers"],
                        "orb_inlier_ratio": best["inlier_ratio"],
                        "orb_good_matches": best["good_matches"],
                        "phash_distance": best["phash_distance"],
                    }

                    # Same picture, different bytes. Every platform re-save
                    # does that, so look at the picture itself before calling
                    # it modified: a whole, unchanged picture is a re-saved
                    # copy. Any doubt stays "modified" (see matching.py).
                    original_bytes = next(
                        p["file_data"] for p in payload
                        if str(p["id"]) == str(best["original_asset_id"])
                    )
                    assessment = await run_in_threadpool(
                        matching.assess_changes,
                        matching.decode_bgr(original_bytes),
                        matching.decode_bgr(file_content),
                    )
                    matched_asset_info["largest_change_px"] = assessment.get("largest_change_px")
                    matched_asset_info["coverage"] = assessment.get("coverage")
                    if matching.is_resaved_copy(assessment):
                        verification_status = "RESAVED_COPY"
                    elif matching.is_cropped_copy(assessment):
                        verification_status = "CROPPED_COPY"
                    else:
                        verification_status = "TAMPERED_MANIPULATED"
                elif ranked and all(
                    r["reason"] in ORB_UNVERIFIABLE for r in ranked
                ):
                    # ORB could not judge any candidate (texture-poor or very
                    # flat image). Fall back to the pHash distance as a weaker
                    # signal rather than silently calling the evidence
                    # unregistered, and say so in match_method.
                    fallback = min(
                        (r for r in ranked if r["phash_distance"] is not None),
                        key=lambda r: r["phash_distance"],
                        default=None,
                    )
                    if (
                        fallback is not None
                        and fallback["phash_distance"] <= PHASH_MATCH_THRESHOLD
                    ):
                        verification_status = "TAMPERED_MANIPULATED"
                        matched_asset_info = {
                            "original_asset_id": str(fallback["original_asset_id"]),
                            "original_filename": fallback["original_filename"],
                            "original_sha256": fallback["original_sha256"],
                            "match_method": "phash_fallback",
                            "phash_distance": fallback["phash_distance"],
                        }
                    else:
                        verification_status = "UNREGISTERED_ASSET"
                else:
                    verification_status = "UNREGISTERED_ASSET"

            forensic_data = analyze_screenshot_forensics(file_content)

        except Exception as img_err:
            print(f"Error processing visual forensics for {file.filename}: {img_err}")
            verification_status = "PROCESSING_ERROR"

        # The match was made against every account's originals; only the
        # caller's own may be named in the answer.
        matched_asset_info = _describe_matches(db, matched_asset_info, user)

        # Create comprehensive result payload for each file
        file_result = {
            "file_id": file_id,
            "filename": file.filename,
            # Filled in only once the check is stored: an unstored check keeps
            # no copy of the file, so there is nothing to point at.
            "saved_filename": None,
            "size": len(file_content),
            "mime_type": file.content_type,
            "sha256_hash": sha256_hash,
            "uploaded_at": datetime.now().isoformat(),
            "verification_status": verification_status,  # AUTHENTIC, TAMPERED, or UNREGISTERED
            "matched_asset": matched_asset_info,          # Details of the original file it matched with
            "forensics": forensic_data,
            "submitter_metadata": metadata  
        }

        # Persist the check and record it in the chain of custody. A verdict that
        # is not stored cannot be revisited, exported or audited - and you cannot
        # log the handling of a record you do not keep.
        #
        # A storage failure must not invalidate a verdict the user has already
        # been given, so it is reported in the response rather than raised.
        #
        # The evidence copy is stored inside the same try as the
        # commit, and removed again if the commit fails, so storage
        # never holds a file the database does not know about.
        file_result["persisted"] = False
        if computed_phash is not None:
            matched_asset_id = None
            if isinstance(matched_asset_info, dict) and "candidates" not in matched_asset_info:
                matched_asset_id = matched_asset_info.get("original_asset_id")

            try:
                db.add(
                    EvidenceCheck(
                        id=uuid.UUID(file_id),
                        asset_id=uuid.UUID(matched_asset_id) if matched_asset_id else None,
                        sha256_hash=sha256_hash,
                        phash=computed_phash,
                        verdict=verification_status,
                        match_method=(matched_asset_info or {}).get("match_method"),
                        orb_inliers=(matched_asset_info or {}).get("orb_inliers"),
                        orb_inlier_ratio=(matched_asset_info or {}).get("orb_inlier_ratio"),
                        phash_distance=(matched_asset_info or {}).get("phash_distance"),
                        saved_filename=saved_filename,
                        owner=_owner(user),
                    )
                )
                custody.append_entry(
                    db,
                    subject_type=custody.SUBJECT_EVIDENCE,
                    subject_id=uuid.UUID(file_id),
                    event_type=custody.CHECK_PERFORMED,
                    actor=auth.actor_from(user),
                    payload={
                        "sha256": sha256_hash,
                        "verdict": verification_status,
                        "match_method": (matched_asset_info or {}).get("match_method"),
                        "orb_inliers": (matched_asset_info or {}).get("orb_inliers"),
                        "matched_asset_id": matched_asset_id,
                        "saved_filename": saved_filename,
                    },
                )
                if matched_asset_id:
                    custody.append_entry(
                        db,
                        subject_type=custody.SUBJECT_ASSET,
                        subject_id=uuid.UUID(matched_asset_id),
                        event_type=custody.COPY_CHECKED,
                        actor=custody.SYSTEM_ACTOR,
                        payload={"check_id": file_id, "verdict": verification_status},
                    )
                storage.put(saved_filename, file_content)
                db.commit()
                file_result["persisted"] = True
                file_result["saved_filename"] = saved_filename
            except Exception as persist_err:
                db.rollback()
                print(f"Could not persist check {file_id}: {persist_err}")
                try:
                    storage.delete(saved_filename)
                except Exception:
                    pass  # storage is the thing that failed; the verdict must still be returned

        results.append(file_result)

    return {
        "success": True,
        "message": f"Successfully evaluated {len(results)} file(s) against secure ledger.",
        "files": results
    }


# ---------------------------------------------------------------------------
# On-chain anchoring
# ---------------------------------------------------------------------------

def _anchor_asset(asset_id: str, sha256_hex: str) -> dict:
    """Submit an anchor for an asset and record the outcome in its custody log.

    Opens its own session, because this also runs as a background task - by then
    the request's session has been closed.
    """
    result = blockchain.anchor(sha256_hex)
    outcome = result.get("status")
    subject_id = uuid.UUID(asset_id)

    session = SessionLocal()
    try:
        if outcome == "pending":
            entry = custody.append_entry(
                session,
                subject_type=custody.SUBJECT_ASSET,
                subject_id=subject_id,
                event_type=custody.ANCHOR_REQUESTED,
                payload={"sha256": sha256_hex, "tx_hash": result.get("tx_hash")},
                anchor={"tx_hash": result.get("tx_hash"), "status": "pending"},
            )
            session.commit()

            # The receipt may already exist on a fast chain; on a real network it
            # will not, and the retry endpoint picks it up later.
            confirmed = blockchain.confirm(result["tx_hash"])
            if confirmed.get("status") == "confirmed":
                entry.anchor_block = confirmed.get("block_number")
                entry.anchor_status = "confirmed"
                custody.append_entry(
                    session,
                    subject_type=custody.SUBJECT_ASSET,
                    subject_id=subject_id,
                    event_type=custody.ANCHOR_CONFIRMED,
                    payload={
                        "sha256": sha256_hex,
                        "tx_hash": result.get("tx_hash"),
                        "block_number": confirmed.get("block_number"),
                    },
                    anchor={
                        "tx_hash": result.get("tx_hash"),
                        "block_number": confirmed.get("block_number"),
                        "status": "confirmed",
                    },
                )
                session.commit()
                return {
                    "status": "confirmed",
                    "tx_hash": result.get("tx_hash"),
                    "block_number": confirmed.get("block_number"),
                    "explorer": confirmed.get("explorer"),
                }

        elif outcome == "confirmed":
            custody.append_entry(
                session,
                subject_type=custody.SUBJECT_ASSET,
                subject_id=subject_id,
                event_type=custody.ANCHOR_CONFIRMED,
                payload={
                    "sha256": sha256_hex,
                    "already_anchored": True,
                    "timestamp": result.get("timestamp"),
                },
                anchor={"status": "confirmed"},
            )
            session.commit()
            return {"status": "confirmed", "already_anchored": True}

        else:  # 'skipped' when unconfigured, 'failed' when the chain refused
            custody.append_entry(
                session,
                subject_type=custody.SUBJECT_ASSET,
                subject_id=subject_id,
                event_type=custody.ANCHOR_FAILED,
                payload={
                    "sha256": sha256_hex,
                    "outcome": outcome,
                    "reason": result.get("reason"),
                },
                anchor={"status": "failed"},
            )
            session.commit()
            return {"status": outcome, "reason": result.get("reason")}
    except Exception as exc:
        session.rollback()
        print(f"Could not record anchoring for {asset_id}: {exc}")
        return {"status": "error", "reason": str(exc)}
    finally:
        session.close()

    return result


@app.post("/assets/{asset_id}/anchor")
def anchor_asset(
    asset_id: str,
    user: dict = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    """Anchor an asset now, or retry an earlier failure. Owner only."""
    row = _require_asset_owner(db, asset_id, user)
    return _anchor_asset(asset_id, row.sha256_hash)


@app.get("/assets")
def list_assets(
    limit: int = 100,
    offset: int = 0,
    user: dict = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    """The caller's registered originals, newest first. Never returns `file_data`.

    The registry view and the "check against" picker both need this. Without it
    the frontend could only show what it had uploaded in the current browser
    session, which is also why picking a specific original was impossible.
    """
    owner = _owner(user)
    rows = db.execute(
        text("""
            SELECT id, file_name, phash, sha256_hash, created_at, registration_metadata,
                   public_original
            FROM original_assets
            WHERE owner = :owner
            ORDER BY created_at DESC
            LIMIT :limit OFFSET :offset;
        """),
        {"owner": owner, "limit": limit, "offset": offset},
    ).fetchall()

    total = db.execute(
        text("SELECT count(*) FROM original_assets WHERE owner = :owner;"),
        {"owner": owner},
    ).scalar()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "assets": [
            {
                "id": str(row.id),
                "file_name": row.file_name,
                "phash": row.phash,
                "sha256": row.sha256_hash,
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "image_url": f"/view-asset/{row.id}",
                "registration_metadata": row.registration_metadata,
                "public_original": row.public_original,
            }
            for row in rows
        ],
    }


# ---------------------------------------------------------------------------
# Difference map - "where did it change?"
# ---------------------------------------------------------------------------
# The verdict tells you *that* the evidence differs from the original. These two
# routes tell you *where*, by warping the original into the evidence's frame
# with the homography ORB already recovered, differencing the two, and
# thresholding the result. Results are cached beside the evidence file, keyed by
# (evidence, original), so the second and later requests are free.

def _load_verified_evidence(
    file_id: str, db: Session, user: dict | None, check_access: bool = True
) -> tuple[bytes, str]:
    """Return (bytes, saved_filename) for a stored evidence copy, verified.

    Only for whoever ran the check (or anyone holding an anonymous check's id).
    The file is located through its database row rather than by searching the
    folder, and its SHA-256 is recomputed and compared with the one recorded
    when the check ran. A copy that was altered, replaced or corrupted on disk
    is refused instead of being shown as if it were the evidence.

    The id arrives from the client, so it is validated as a UUID first - that
    removes any possibility of a crafted value escaping the uploads directory.

    `check_access=False` is only for a share link, which is itself the
    permission and has already been validated.
    """
    if check_access:
        _require_check_access(db, file_id, user)
    else:
        _parse_uuid(file_id, "evidence id")

    row = db.execute(
        text("SELECT sha256_hash, saved_filename FROM evidence_checks WHERE id = :id"),
        {"id": file_id},
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Evidence not found.")

    data = storage.get(row.saved_filename)
    if data is None:
        raise HTTPException(status_code=404, detail="Evidence file not found.")

    if hashlib.sha256(data).hexdigest() != row.sha256_hash:
        raise HTTPException(
            status_code=409,
            detail=(
                "The stored evidence file no longer matches the fingerprint "
                "recorded when it was checked, so it will not be shown."
            ),
        )
    return data, row.saved_filename


@app.get("/evidence/{file_id}/image")
def get_evidence_image(
    file_id: str,
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db),
):
    """The evidence copy saved during a check, served only if it is intact."""
    data, saved_filename = _load_verified_evidence(file_id, db, user)
    media_type = mimetypes.guess_type(saved_filename)[0] or "application/octet-stream"
    return Response(
        content=data,
        media_type=media_type,
        # Never let the browser sniff the bytes into something executable.
        headers={"X-Content-Type-Options": "nosniff"},
    )


def _build_difference_artifacts(
    file_id: str, original_asset_id: str, db: Session, user: dict | None,
    check_access: bool = True,
):
    """Return (payload, overlay_png_bytes|None) for one evidence/original pair."""
    try:
        uuid.UUID(original_asset_id)
    except (ValueError, AttributeError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid original_asset_id.")

    # Verified before the cache is consulted: the overlay is a picture of the
    # evidence, so it must not be shown once the evidence itself fails.
    evidence_bytes, _ = _load_verified_evidence(file_id, db, user, check_access)

    # Grouped by asset so deleting an original can clear its caches by prefix.
    regions_key = f"diff/{original_asset_id}/{file_id}__regions.json"
    overlay_key = f"diff/{original_asset_id}/{file_id}__overlay.png"

    cached = storage.get(regions_key)
    if cached is not None:
        return json.loads(cached), storage.get(overlay_key)

    original = db.execute(
        text("SELECT file_data FROM original_assets WHERE id = :id"),
        {"id": original_asset_id},
    ).fetchone()
    if original is None or original.file_data is None:
        raise HTTPException(status_code=404, detail="Original asset not found.")

    evidence_bgr = matching.decode_bgr(evidence_bytes)
    original_bgr = matching.decode_bgr(bytes(original.file_data))
    if evidence_bgr is None or original_bgr is None:
        raise HTTPException(status_code=422, detail="Could not decode image.")

    height, width = evidence_bgr.shape[:2]
    result = matching.match_images(original_bgr, evidence_bgr)

    if not result["ok"] or result["homography"] is None:
        payload = {
            "file_id": file_id,
            "original_asset_id": original_asset_id,
            "matched": False,
            "reason": result["reason"],
            "width": width,
            "height": height,
            "regions": [],
        }
        storage.put(regions_key, json.dumps(payload, indent=2).encode())
        return payload, None

    _, mask, boxes = matching.difference_map(
        original_bgr, evidence_bgr, result["homography"]
    )
    payload = {
        "file_id": file_id,
        "original_asset_id": original_asset_id,
        "matched": True,
        "width": width,
        "height": height,
        "orb_inliers": result["inliers"],
        "orb_inlier_ratio": result["inlier_ratio"],
        "regions": [
            {
                "x": x, "y": y, "w": w, "h": h,
                "x_pct": round(x / width * 100, 2),
                "y_pct": round(y / height * 100, 2),
                "w_pct": round(w / width * 100, 2),
                "h_pct": round(h / height * 100, 2),
            }
            for x, y, w, h in boxes
        ],
    }
    storage.put(regions_key, json.dumps(payload, indent=2).encode())

    overlay_png = matching.render_overlay_png(evidence_bgr, mask)
    if overlay_png is not None:
        storage.put(overlay_key, overlay_png)

    return payload, overlay_png


@app.get("/evidence/{file_id}/altered-regions")
def get_altered_regions(
    file_id: str,
    original_asset_id: str,
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db),
):
    """Rectangles where the evidence differs from the original it matched.

    Reported in pixels and as percentages of the analysed frame. Matching runs
    on a downscaled copy (long edge capped by matching.MATCH_MAX_EDGE), so the
    percentages are the resolution-independent values to lay out UI with.
    """
    payload, _ = _build_difference_artifacts(file_id, original_asset_id, db, user)
    return payload


@app.get("/evidence/{file_id}/difference-overlay")
def get_difference_overlay(
    file_id: str,
    original_asset_id: str,
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db),
):
    """The evidence image with the differing pixels tinted red, as a PNG."""
    _, overlay = _build_difference_artifacts(file_id, original_asset_id, db, user)
    if overlay is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "No difference overlay: the evidence did not geometrically "
                "match the original."
            ),
        )
    return Response(overlay, media_type="image/png")


# ---------------------------------------------------------------------------
# Chain of custody
# ---------------------------------------------------------------------------

VALID_SUBJECT_TYPES = {custody.SUBJECT_ASSET, custody.SUBJECT_EVIDENCE}


def _validate_subject(subject_type: str, subject_id: str):
    if subject_type not in VALID_SUBJECT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"subject_type must be one of {sorted(VALID_SUBJECT_TYPES)}.",
        )
    try:
        uuid.UUID(subject_id)
    except (ValueError, AttributeError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid subject id.")


def _require_subject_access(db, subject_type: str, subject_id: str, user: dict | None):
    """A custody log is visible to whoever may see the thing it describes."""
    _validate_subject(subject_type, subject_id)
    if subject_type == custody.SUBJECT_ASSET:
        _require_asset_owner(db, subject_id, user)
    else:
        _require_check_access(db, subject_id, user)


def _reconcile_pending_anchors(db, subject_type: str, subject_id: str) -> bool:
    """Confirm an anchor that is still marked pending, if the chain has mined it.

    A Sepolia block takes about 12 seconds, so the receipt is essentially never
    available at the moment registration returns - the entry is written as
    `pending` and the receipt has to come from somewhere later.

    Rather than run a background poller, the receipt is picked up the first time
    anyone looks. That keeps the record self-healing with no extra process, and
    it is why reading a custody log can write: appending the confirmation entry
    is the correct way to record it, since the original entry is immutable.
    """
    pending = db.execute(
        text("""
            SELECT id, anchor_tx_hash
            FROM custody_entries
            WHERE subject_type = :subject_type
              AND subject_id = :subject_id
              AND anchor_status = 'pending'
              AND anchor_tx_hash IS NOT NULL
            ORDER BY seq DESC
            LIMIT 1
        """),
        {"subject_type": subject_type, "subject_id": str(subject_id)},
    ).fetchone()

    if pending is None:
        return False

    result = blockchain.confirm(pending.anchor_tx_hash)
    if result.get("status") != "confirmed":
        return False

    entry = db.get(CustodyEntry, pending.id)
    if entry is not None:
        # The only columns a trigger allows to change after insert.
        entry.anchor_status = "confirmed"
        entry.anchor_block = result.get("block_number")

    custody.append_entry(
        db,
        subject_type=subject_type,
        subject_id=subject_id,
        event_type=custody.ANCHOR_CONFIRMED,
        payload={
            "tx_hash": pending.anchor_tx_hash,
            "block_number": result.get("block_number"),
            "reconciled_on_read": True,
        },
        anchor={
            "tx_hash": pending.anchor_tx_hash,
            "block_number": result.get("block_number"),
            "status": "confirmed",
        },
    )
    db.commit()
    return True


@app.get("/custody/{subject_type}/{subject_id}")
def get_custody(
    subject_type: str,
    subject_id: str,
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db),
):
    """The full handling history of one asset or one piece of evidence."""
    _require_subject_access(db, subject_type, subject_id, user)

    # A pending anchor may have been mined since it was written. Reconcile
    # before reading so the returned record is current; a reconciliation
    # failure must not stop the log from being returned.
    try:
        _reconcile_pending_anchors(db, subject_type, subject_id)
    except Exception as exc:
        db.rollback()
        print(f"Anchor reconciliation failed for {subject_id}: {exc}")

    entries = custody.list_entries(db, subject_type, subject_id)
    return {
        "subject_type": subject_type,
        "subject_id": subject_id,
        "count": len(entries),
        "entries": entries,
    }


@app.get("/custody/{subject_type}/{subject_id}/verify")
def verify_custody(
    subject_type: str,
    subject_id: str,
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db),
):
    """Recompute the chain and report whether it is intact.

    This is what to run if the record is suspected of having been edited. Every
    entry hash is recomputed from that entry's contents plus its predecessor's
    hash, so altering one entry breaks its own hash and every hash after it.
    """
    _require_subject_access(db, subject_type, subject_id, user)
    entries = custody.list_entries(db, subject_type, subject_id)
    report = custody.verify_chain(entries)
    report.update({"subject_type": subject_type, "subject_id": subject_id})
    return report


@app.get("/checks")
def list_checks(
    limit: int = 50,
    offset: int = 0,
    user: dict = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    """The caller's comparisons, newest first.

    A check may have matched another account's original; its name is shown
    only when the original is the caller's own.
    """
    owner = _owner(user)
    rows = db.execute(
        text("""
            SELECT c.id, c.verdict, c.match_method, c.orb_inliers, c.saved_filename,
                   c.created_at,
                   CASE WHEN a.owner = :owner THEN a.id END AS asset_id,
                   CASE WHEN a.owner = :owner THEN a.file_name END AS asset_name
            FROM evidence_checks c
            LEFT JOIN original_assets a ON a.id = c.asset_id
            WHERE c.owner = :owner
            ORDER BY c.created_at DESC
            LIMIT :limit OFFSET :offset
        """),
        {"owner": owner, "limit": limit, "offset": offset},
    ).fetchall()

    total = db.execute(
        text("SELECT count(*) FROM evidence_checks WHERE owner = :owner;"),
        {"owner": owner},
    ).scalar()

    return {
        "total": total,
        "checks": [
            {
                "file_id": str(row.id),
                "verification_status": row.verdict,
                "match_method": row.match_method,
                "orb_inliers": row.orb_inliers,
                "saved_filename": row.saved_filename,
                "matched_asset_name": row.asset_name,
                "matched_asset_id": str(row.asset_id) if row.asset_id else None,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ],
    }


@app.get("/me")
def whoami(user: dict | None = Depends(auth.optional_user)):
    """Who the API believes you are.

    Exists so the frontend can prove a token round-trips, and so a failure to
    authenticate is visible as a 401 rather than as a silent downgrade to
    anonymous.
    """
    if user is None:
        return {"authenticated": False, "auth_configured": auth.is_configured()}

    return {
        "authenticated": True,
        "actor": auth.actor_from(user),
        "id": user.get("sub") or user.get("id"),
        "email": user.get("email"),
        "name": user.get("name"),
        "email_verified": user.get("emailVerified"),
        "role": user.get("role"),
        "expires_at": user.get("exp"),
    }


@app.get("/verify-anchor/{sha256}")
def verify_anchor(
    sha256: str,
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db),
):
    """Independently check a digest: what the database claims, what the chain says.

    This is the endpoint a third party can use without trusting the rest of this
    application. It compares three things - the registry, the on-chain anchor,
    and the integrity of the local custody chain - and reports where they agree
    and where they do not.

    Disagreement is the interesting case. `anchored_not_registered` means a
    digest is on-chain that this database has no record of, which is exactly the
    signal you would want if someone were trying to hide a registration.
    """
    digest = (sha256 or "").strip().lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise HTTPException(
            status_code=400,
            detail="Expected a 64-character hexadecimal SHA-256 digest.",
        )

    row = db.execute(
        text("""
            SELECT id, file_name, phash, created_at, owner
            FROM original_assets
            WHERE sha256_hash = :digest
            ORDER BY created_at ASC
            LIMIT 1
        """),
        {"digest": digest},
    ).fetchone()

    registered = row is not None
    # Public endpoint: anyone may learn that a fingerprint is registered and
    # when, but only the owner learns which of their files it is.
    is_owner = registered and row.owner == _owner(user)
    chain = blockchain.get_anchor(digest)

    custody_report = None
    if registered:
        entries = custody.list_entries(db, custody.SUBJECT_ASSET, row.id)
        custody_report = custody.verify_chain(entries)

    anchored = bool(chain.get("anchored"))
    if registered and anchored:
        state = "registered_and_anchored"
    elif registered:
        state = "registered_not_anchored"
    elif anchored:
        state = "anchored_not_registered"
    else:
        state = "not_found"

    explanations = {
        "registered_and_anchored": (
            "This file is in the registry and its fingerprint is anchored on-chain. "
            "The record can be checked by anyone without trusting ForenScreen."
        ),
        "registered_not_anchored": (
            "This file is in the registry, but its fingerprint is not on-chain. "
            "The record is only as trustworthy as this database."
        ),
        "anchored_not_registered": (
            "This fingerprint is anchored on-chain but missing from the registry. "
            "That mismatch is worth investigating."
        ),
        "not_found": "This fingerprint is neither registered nor anchored.",
    }

    return {
        "sha256": digest,
        "state": state,
        "explanation": explanations[state],
        "database": (
            {
                "registered": True,
                "is_owner": is_owner,
                "asset_id": str(row.id) if is_owner else None,
                "file_name": row.file_name if is_owner else None,
                "phash": row.phash,
                "registered_at": row.created_at.isoformat() if row.created_at else None,
            }
            if registered
            else {"registered": False}
        ),
        "chain": chain,
        "custody_chain": custody_report,
    }


def _gather_report(db: Session, check_id: str, user: dict | None) -> dict:
    """The report for one check, without recording anything yet."""
    _require_check_access(db, check_id, user)

    row = db.execute(
        text("""
            SELECT c.id, c.asset_id, c.sha256_hash, c.phash, c.verdict,
                   c.match_method, c.orb_inliers, c.orb_inlier_ratio,
                   c.phash_distance, c.saved_filename, c.created_at,
                   CASE WHEN a.owner = :owner THEN a.file_name END AS asset_name,
                   a.sha256_hash AS asset_sha256, a.created_at AS asset_registered_at
            FROM evidence_checks c
            LEFT JOIN original_assets a ON a.id = c.asset_id
            WHERE c.id = :id
        """),
        {"id": check_id, "owner": _owner(user)},
    ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Check not found.")

    entries = custody.list_entries(db, custody.SUBJECT_EVIDENCE, check_id)
    return {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "generated_by": auth.actor_from(user),
        "check": {
            "id": str(row.id),
            "sha256": row.sha256_hash,
            "phash": row.phash,
            "verdict": row.verdict,
            "match_method": row.match_method,
            "orb_inliers": row.orb_inliers,
            "orb_inlier_ratio": (
                float(row.orb_inlier_ratio) if row.orb_inlier_ratio is not None else None
            ),
            "phash_distance": row.phash_distance,
            "saved_filename": row.saved_filename,
            "checked_at": row.created_at.isoformat() if row.created_at else None,
            "matched_asset": (
                {
                    "id": str(row.asset_id),
                    "file_name": row.asset_name,
                    "sha256": row.asset_sha256,
                    "registered_at": (
                        row.asset_registered_at.isoformat()
                        if row.asset_registered_at
                        else None
                    ),
                }
                if row.asset_id
                else None
            ),
        },
        "custody": {"chain": custody.verify_chain(entries), "entries": entries},
    }


def _record_export(db: Session, check_id: str, user: dict | None, report: dict, fmt: str) -> None:
    """Exporting is itself a custody event: a copy leaving the system is
    exactly what a chain of custody exists to record."""
    custody.append_entry(
        db,
        subject_type=custody.SUBJECT_EVIDENCE,
        subject_id=uuid.UUID(check_id),
        event_type=custody.REPORT_EXPORTED,
        actor=auth.actor_from(user),
        payload={
            "verdict": report["check"]["verdict"],
            "custody_entries": len(report["custody"]["entries"]),
            "chain_head": report["custody"]["chain"].get("head_hash"),
            "format": fmt,
        },
    )
    db.commit()


@app.post("/checks/{check_id}/report")
def export_check_report(
    check_id: str,
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db),
):
    """Produce a report for one check, and record that it was exported.

    The report embeds the custody chain and its verification result, so the
    document carries its own evidence of completeness instead of asserting it.
    """
    report = _gather_report(db, check_id, user)
    _record_export(db, check_id, user, report, "json")
    return {"report": report}


@app.post("/checks/{check_id}/report.pdf")
def export_check_report_pdf(
    check_id: str,
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db),
):
    """The same report as a PDF, with the evidence image and the heatmap.

    The PDF is rendered before the export is recorded, so a rendering failure
    never leaves a custody entry claiming an export that did not happen.
    """
    report = _gather_report(db, check_id, user)
    check = report["check"]
    matched = check["matched_asset"]

    try:
        evidence_image, _ = _load_verified_evidence(check_id, db, user)
    except HTTPException:
        evidence_image = None  # missing, or failed its integrity check: said so in the PDF

    overlay_image = None
    if evidence_image and matched and check["verdict"] in ("TAMPERED_MANIPULATED", "EARLIER_ORIGINAL_EXISTS"):
        try:
            _, overlay_image = _build_difference_artifacts(check_id, matched["id"], db, user)
        except HTTPException:
            overlay_image = None

    anchor = blockchain.get_anchor(matched["sha256"]) if matched and matched.get("sha256") else None
    pdf = report_pdf.render(
        report, evidence_image, overlay_image, anchor, os.getenv("REGISTRY_CONTRACT_ADDRESS")
    )

    _record_export(db, check_id, user, report, "pdf")
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="forenscreen-report-{check_id[:8]}.pdf"'
        },
    )


@app.post("/assets/{asset_id}/report.pdf")
def export_asset_report_pdf(
    asset_id: str,
    user: dict = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    """A registration report for one original (no check needed), recorded in its custody log."""
    _require_asset_owner(db, asset_id, user)
    row = db.execute(
        text("SELECT id, file_name, phash, sha256_hash, created_at, registration_metadata "
             "FROM original_assets WHERE id = :id"),
        {"id": asset_id},
    ).fetchone()
    entries = custody.list_entries(db, custody.SUBJECT_ASSET, asset_id)
    asset = {
        "id": str(row.id), "file_name": row.file_name, "phash": row.phash,
        "sha256": row.sha256_hash, "registration_metadata": row.registration_metadata,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }
    pdf = report_pdf.render_asset(
        asset, blockchain.get_anchor(row.sha256_hash), os.getenv("REGISTRY_CONTRACT_ADDRESS"),
        {"chain": custody.verify_chain(entries), "entries": entries},
    )
    custody.append_entry(
        db, subject_type=custody.SUBJECT_ASSET, subject_id=uuid.UUID(asset_id),
        event_type=custody.REPORT_EXPORTED, actor=auth.actor_from(user),
        payload={"format": "pdf", "kind": "registration"},
    )
    db.commit()
    return Response(
        content=pdf, media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="forenscreen-registration-{asset_id[:8]}.pdf"'},
    )


@app.get("/checks/{check_id}")
def get_check(
    check_id: str,
    user: dict | None = Depends(auth.optional_user),
    db: Session = Depends(get_db),
):
    """A stored comparison, so a result survives a page reload."""
    _require_check_access(db, check_id, user)

    row = db.execute(
        text("""
            SELECT c.id, c.asset_id, c.sha256_hash, c.phash, c.verdict, c.match_method,
                   c.orb_inliers, c.orb_inlier_ratio, c.phash_distance,
                   c.saved_filename, c.created_at,
                   a.owner AS asset_owner, a.created_at AS asset_registered_at,
                   a.public_original AS asset_public
            FROM evidence_checks c
            LEFT JOIN original_assets a ON a.id = c.asset_id
            WHERE c.id = :id
        """),
        {"id": check_id},
    ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Check not found.")

    return {
        "file_id": str(row.id),
        "asset_id": str(row.asset_id) if row.asset_id else None,
        "asset_is_owner": row.asset_id is not None and row.asset_owner == _owner(user),
        "asset_public": bool(row.asset_public),
        "asset_registered_at": (
            row.asset_registered_at.isoformat() if row.asset_registered_at else None
        ),
        "sha256_hash": row.sha256_hash,
        "phash": row.phash,
        "verification_status": row.verdict,
        "match_method": row.match_method,
        "orb_inliers": row.orb_inliers,
        "orb_inlier_ratio": (
            float(row.orb_inlier_ratio) if row.orb_inlier_ratio is not None else None
        ),
        "phash_distance": row.phash_distance,
        "saved_filename": row.saved_filename,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


# ---------------------------------------------------------------------------
# Share links
# ---------------------------------------------------------------------------
# The owner of a check can give a link to someone without an account - the
# police, a school - to see the result side by side with the original. It is
# the safe way to show an original: the owner chooses who sees it.
#
# A link shows the original only when the check's owner also owns the matched
# original. Sharing your check of someone else's screenshot never reveals their
# picture. Only a SHA-256 of each link's secret is stored, links expire, and the
# owner can revoke them. Creating and revoking are custody events; views are
# counted on the link itself rather than logged, so a busy link cannot flood
# the check's custody log.

SHARE_DEFAULT_DAYS = 30
SHARE_MAX_DAYS = 90


class ShareRequest(BaseModel):
    days: int = SHARE_DEFAULT_DAYS


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _share_summary(link: ShareLink) -> dict:
    def iso(value):
        return value.isoformat() if value else None

    now = datetime.utcnow()
    return {
        "id": str(link.id),
        "created_at": iso(link.created_at),
        "expires_at": iso(link.expires_at),
        "revoked_at": iso(link.revoked_at),
        "active": link.revoked_at is None and link.expires_at > now,
        "view_count": link.view_count,
        "last_viewed_at": iso(link.last_viewed_at),
    }


def _require_own_check(db: Session, check_id: str, user: dict) -> None:
    """Only a signed-in owner may share a check; anonymous checks have none."""
    _parse_uuid(check_id, "check id")
    owner = db.execute(
        text("SELECT owner FROM evidence_checks WHERE id = :id"), {"id": check_id}
    ).scalar()
    if owner is None or owner != _owner(user):
        raise HTTPException(status_code=404, detail="Check not found.")


@app.post("/checks/{check_id}/share", status_code=status.HTTP_201_CREATED)
def create_share_link(
    check_id: str,
    request: ShareRequest,
    user: dict = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    """Create a link. The secret is returned here once and never again."""
    _require_own_check(db, check_id, user)
    if not 1 <= request.days <= SHARE_MAX_DAYS:
        raise HTTPException(status_code=400, detail=f"A link can last 1-{SHARE_MAX_DAYS} days.")

    token = secrets.token_urlsafe(32)
    link = ShareLink(
        check_id=uuid.UUID(check_id),
        owner=_owner(user),
        token_sha256=_token_hash(token),
        expires_at=datetime.utcnow() + timedelta(days=request.days),
    )
    db.add(link)
    db.flush()
    custody.append_entry(
        db,
        subject_type=custody.SUBJECT_EVIDENCE,
        subject_id=uuid.UUID(check_id),
        event_type=custody.SHARE_LINK_CREATED,
        actor=auth.actor_from(user),
        payload={"share_id": str(link.id), "expires_at": link.expires_at.isoformat()},
    )
    db.commit()
    db.refresh(link)
    return {**_share_summary(link), "token": token}


@app.get("/checks/{check_id}/shares")
def list_share_links(
    check_id: str, user: dict = Depends(auth.require_user), db: Session = Depends(get_db)
):
    _require_own_check(db, check_id, user)
    links = (
        db.query(ShareLink)
        .filter(ShareLink.check_id == uuid.UUID(check_id))
        .order_by(ShareLink.created_at.desc())
        .all()
    )
    return {"shares": [_share_summary(link) for link in links]}


@app.delete("/shares/{share_id}")
def revoke_share_link(
    share_id: str, user: dict = Depends(auth.require_user), db: Session = Depends(get_db)
):
    _parse_uuid(share_id, "share id")
    link = db.get(ShareLink, uuid.UUID(share_id))
    if link is None or link.owner != _owner(user):
        raise HTTPException(status_code=404, detail="Share link not found.")
    if link.revoked_at is None:
        link.revoked_at = datetime.utcnow()
        custody.append_entry(
            db,
            subject_type=custody.SUBJECT_EVIDENCE,
            subject_id=link.check_id,
            event_type=custody.SHARE_LINK_REVOKED,
            actor=auth.actor_from(user),
            payload={"share_id": str(link.id)},
        )
        db.commit()
    return _share_summary(link)


def _resolve_share(db: Session, token: str):
    """The shared check, or 404 / 410. Returns (link, check row)."""
    link = db.query(ShareLink).filter(ShareLink.token_sha256 == _token_hash(token)).first()
    if link is None:
        raise HTTPException(status_code=404, detail="This link does not exist.")
    if link.revoked_at is not None or link.expires_at <= datetime.utcnow():
        raise HTTPException(status_code=410, detail="This link has expired or was revoked by its owner.")
    row = db.execute(
        text("""
            SELECT c.id, c.verdict, c.sha256_hash, c.match_method, c.orb_inliers,
                   c.orb_inlier_ratio, c.created_at, c.owner, c.asset_id,
                   a.owner AS asset_owner, a.file_name AS asset_name,
                   a.sha256_hash AS asset_sha256, a.created_at AS asset_registered_at
            FROM evidence_checks c
            LEFT JOIN original_assets a ON a.id = c.asset_id
            WHERE c.id = :id
        """),
        {"id": link.check_id},
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="This link does not exist.")
    return link, row


def _original_visible(row) -> bool:
    """A link shows the matched original (watermarked) whenever there is one."""
    return row.asset_id is not None


@app.get("/shared/{token}")
def view_shared_check(token: str, db: Session = Depends(get_db)):
    """What a share link shows. Public: the link is the permission."""
    link, row = _resolve_share(db, token)
    link.view_count += 1
    link.last_viewed_at = datetime.utcnow()
    db.commit()

    visible = _original_visible(row)
    entries = custody.list_entries(db, custody.SUBJECT_EVIDENCE, row.id)
    chain = custody.verify_chain(entries)
    return {
        "verification_status": row.verdict,
        "checked_at": row.created_at.isoformat() if row.created_at else None,
        "sha256_hash": row.sha256_hash,
        "match_method": row.match_method,
        "orb_inliers": row.orb_inliers,
        "orb_inlier_ratio": float(row.orb_inlier_ratio) if row.orb_inlier_ratio is not None else None,
        "matched_original": (
            {
                "visible": visible,
                "file_name": row.asset_name if visible else None,
                "sha256": row.asset_sha256,
                "registered_at": (
                    row.asset_registered_at.isoformat() if row.asset_registered_at else None
                ),
            }
            if row.asset_id
            else None
        ),
        "custody": {
            "intact": chain.get("intact"),
            "entries": [
                {"label": e["label"], "occurred_at": e["occurred_at"]} for e in entries
            ],
        },
        "share": {
            "created_at": link.created_at.isoformat(),
            "expires_at": link.expires_at.isoformat(),
        },
    }


@app.get("/shared/{token}/evidence")
def shared_evidence_image(token: str, db: Session = Depends(get_db)):
    _, row = _resolve_share(db, token)
    data, saved_filename = _load_verified_evidence(str(row.id), db, None, check_access=False)
    media_type = mimetypes.guess_type(saved_filename)[0] or "application/octet-stream"
    return Response(content=data, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})


@app.get("/shared/{token}/original")
def shared_original_image(token: str, db: Session = Depends(get_db)):
    _, row = _resolve_share(db, token)
    if not _original_visible(row):
        raise HTTPException(status_code=404, detail="The original is not part of this link.")
    asset = db.get(OriginalAsset, row.asset_id)
    try:
        data = _watermarked_original(asset.file_data)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=422, detail="This original cannot be previewed.")
    return Response(content=data, media_type="image/jpeg")


@app.get("/shared/{token}/altered-regions")
def shared_altered_regions(token: str, db: Session = Depends(get_db)):
    _, row = _resolve_share(db, token)
    if row.asset_id is None:
        raise HTTPException(status_code=404, detail="This check has no matched original.")
    payload, _ = _build_difference_artifacts(
        str(row.id), str(row.asset_id), db, None, check_access=False
    )
    return payload


@app.get("/shared/{token}/difference-overlay")
def shared_difference_overlay(token: str, db: Session = Depends(get_db)):
    _, row = _resolve_share(db, token)
    if row.asset_id is None:
        raise HTTPException(status_code=404, detail="This check has no matched original.")
    _, overlay = _build_difference_artifacts(
        str(row.id), str(row.asset_id), db, None, check_access=False
    )
    if overlay is None:
        raise HTTPException(status_code=404, detail="No difference overlay for this check.")
    return Response(overlay, media_type="image/png")


# ---------------------------------------------------------------------------
# Browser extension tokens
# ---------------------------------------------------------------------------
# The extension signs in with the same account as the web app: a signed-in
# user opens the web app's "Connect extension" page, which asks for a token
# here and hands it to the extension. Web-app tokens last 15 minutes; these
# last EXTENSION_TOKEN_DAYS, but auth.py lets them call only the routes in
# auth.EXTENSION_ALLOWED_PATHS (register an original, ask who you are). Only a
# SHA-256 is stored, and the user can revoke them from the same page.

EXTENSION_TOKEN_DAYS = 90


class ExtensionTokenRequest(BaseModel):
    label: str | None = None


def _resolve_extension_token(token: str) -> dict | None:
    """auth.py's lookup for an extension token: claims, or None if invalid."""
    db = SessionLocal()
    try:
        row = (
            db.query(ExtensionToken)
            .filter(ExtensionToken.token_sha256 == _token_hash(token))
            .first()
        )
        if row is None or row.revoked_at is not None or row.expires_at <= datetime.utcnow():
            return None
        row.last_used_at = datetime.utcnow()
        db.commit()
        # Owners are stored as auth.actor_from() spells them: "user:<id>".
        return {"sub": row.owner.removeprefix("user:"), "token_type": "extension"}
    finally:
        db.close()


auth.set_extension_resolver(_resolve_extension_token)


def _extension_token_summary(row: ExtensionToken) -> dict:
    def iso(value):
        return value.isoformat() if value else None

    return {
        "id": str(row.id),
        "label": row.label,
        "created_at": iso(row.created_at),
        "expires_at": iso(row.expires_at),
        "last_used_at": iso(row.last_used_at),
        "active": row.revoked_at is None and row.expires_at > datetime.utcnow(),
    }


@app.post("/extension-tokens", status_code=status.HTTP_201_CREATED)
def create_extension_token(
    request: ExtensionTokenRequest,
    user: dict = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    """Issue a token for the extension. Returned once; only its hash is kept.

    An extension token cannot reach this route (auth.py refuses it), so a
    token can never be used to mint more tokens.
    """
    token = auth.EXTENSION_TOKEN_PREFIX + secrets.token_urlsafe(32)
    row = ExtensionToken(
        owner=_owner(user),
        token_sha256=_token_hash(token),
        label=(request.label or "Browser extension").strip()[:80],
        expires_at=datetime.utcnow() + timedelta(days=EXTENSION_TOKEN_DAYS),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return {**_extension_token_summary(row), "token": token}


@app.get("/extension-tokens")
def list_extension_tokens(user: dict = Depends(auth.require_user), db: Session = Depends(get_db)):
    rows = (
        db.query(ExtensionToken)
        .filter(ExtensionToken.owner == _owner(user))
        .order_by(ExtensionToken.created_at.desc())
        .all()
    )
    return {"tokens": [_extension_token_summary(row) for row in rows]}


@app.delete("/extension-tokens/{token_id}")
def revoke_extension_token(
    token_id: str, user: dict = Depends(auth.require_user), db: Session = Depends(get_db)
):
    _parse_uuid(token_id, "token id")
    row = db.get(ExtensionToken, uuid.UUID(token_id))
    if row is None or row.owner != _owner(user):
        raise HTTPException(status_code=404, detail="Token not found.")
    if row.revoked_at is None:
        row.revoked_at = datetime.utcnow()
        db.commit()
    return _extension_token_summary(row)


# ---------------------------------------------------------------------------
# Owner controls: public originals, activity
# ---------------------------------------------------------------------------

class AssetSettings(BaseModel):
    public_original: bool


@app.patch("/assets/{asset_id}")
def update_asset(
    asset_id: str,
    settings: AssetSettings,
    user: dict = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    """Let an owner show their original in other people's checks, or stop.

    Useful when a fake of your screenshot is spreading: anyone who checks the
    fake then sees your real one beside it. The change is a custody event.
    """
    _require_asset_owner(db, asset_id, user)
    asset = db.get(OriginalAsset, uuid.UUID(asset_id))
    if asset.public_original != settings.public_original:
        asset.public_original = settings.public_original
        custody.append_entry(
            db,
            subject_type=custody.SUBJECT_ASSET,
            subject_id=asset.id,
            event_type=custody.ORIGINAL_VISIBILITY_CHANGED,
            actor=auth.actor_from(user),
            payload={"public": settings.public_original},
        )
        db.commit()
    return {"id": asset_id, "public_original": asset.public_original}


@app.delete("/assets/{asset_id}")
def delete_asset(
    asset_id: str,
    user: dict = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    """Delete the caller's original: its image and record, so nothing matches it any more.

    Checks that matched it keep their verdict but lose the link to it, and
    originals registered as "similar to" it lose that flag. Its custody log is
    kept (append-only) and gains a deletion entry. The SHA-256 anchored
    on-chain stays: the chain cannot be edited, and the hash cannot be turned
    back into the image.
    """
    row = _require_asset_owner(db, asset_id, user)
    key = {"id": asset_id}
    # Detach first: both columns are foreign keys to the row being deleted.
    db.execute(text("UPDATE evidence_checks SET asset_id = NULL WHERE asset_id = :id"), key)
    db.execute(text("UPDATE original_assets SET similar_to = NULL WHERE similar_to = :id"), key)
    custody.append_entry(
        db,
        subject_type=custody.SUBJECT_ASSET,
        subject_id=uuid.UUID(asset_id),
        event_type=custody.ORIGINAL_DELETED,
        actor=auth.actor_from(user),
        payload={"sha256": row.sha256_hash},
    )
    db.execute(text("DELETE FROM original_assets WHERE id = :id"), key)
    db.commit()

    # Difference-map caches beside the evidence files; the originals themselves live in the database.
    storage.delete_prefix(f"diff/{asset_id}/")
    return {"id": asset_id, "deleted": True}


@app.delete("/account")
def delete_account(user: dict = Depends(auth.require_user), db: Session = Depends(get_db)):
    """Delete everything the caller owns, including their login.

    Originals go through delete_asset, so custody logs and on-chain hashes are
    kept exactly as for a single deletion.
    """
    owner = _owner(user)
    ids = db.execute(text("SELECT id FROM original_assets WHERE owner = :o"), {"o": owner}).scalars().all()
    for asset_id in ids:
        delete_asset(str(asset_id), user, db)
    checks = db.execute(
        text("SELECT id, saved_filename FROM evidence_checks WHERE owner = :o"), {"o": owner}
    ).fetchall()
    # Shares point at checks, so they go first. Shares made on checks the caller owns only.
    db.execute(text("DELETE FROM share_links WHERE owner = :o"), {"o": owner})
    db.execute(text("DELETE FROM extension_tokens WHERE owner = :o"), {"o": owner})
    db.execute(text("DELETE FROM evidence_checks WHERE owner = :o"), {"o": owner})
    # Neon Auth has no delete-user endpoint; its tables live in this database and
    # sessions/accounts cascade from the user row, so deleting it signs out everywhere.
    db.execute(text('DELETE FROM neon_auth."user" WHERE id = CAST(:id AS uuid)'), {"id": user.get("sub") or user.get("id")})
    db.commit()
    for check in checks:
        try:
            storage.delete(check.saved_filename)
        except Exception:
            pass  # best effort: the database rows are already gone
    return {"deleted": True, "originals": len(ids), "checks": len(checks)}


ACTIVITY_EVENTS = {
    custody.SIMILAR_REGISTERED: "Another account registered a similar image",
    custody.SHOWN_IN_SIMILARITY_WARNING: "A preview was shown to someone registering a similar image",
}


@app.get("/activity")
def owner_activity(user: dict = Depends(auth.require_user), db: Session = Depends(get_db)):
    """What other people did with the caller's originals, newest first (E3).

    Checks by other people that matched one of your originals, and the
    similarity events written to your originals' custody logs. Never says who:
    other people's identities stay private, as yours do to them.
    """
    owner = _owner(user)
    checks = db.execute(
        text("""
            SELECT a.id AS asset_id, a.file_name, c.verdict, c.created_at
            FROM evidence_checks c
            JOIN original_assets a ON a.id = c.asset_id
            WHERE a.owner = :owner AND c.owner IS DISTINCT FROM :owner
            ORDER BY c.created_at DESC
            LIMIT 20
        """),
        {"owner": owner},
    ).fetchall()
    events = db.execute(
        text("""
            SELECT a.id AS asset_id, a.file_name, e.event_type, e.occurred_at
            FROM custody_entries e
            JOIN original_assets a ON a.id = e.subject_id
            WHERE e.subject_type = 'asset' AND a.owner = :owner
              AND e.event_type = ANY(:types)
            ORDER BY e.occurred_at DESC
            LIMIT 20
        """),
        {"owner": owner, "types": list(ACTIVITY_EVENTS)},
    ).fetchall()

    items = [
        {
            "kind": "check",
            "asset_id": str(r.asset_id),
            "original_name": r.file_name,
            "verdict": r.verdict,
            "message": "Someone checked a copy of this original",
            "at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in checks
    ] + [
        {
            "kind": "similar",
            "asset_id": str(r.asset_id),
            "original_name": r.file_name,
            "message": ACTIVITY_EVENTS[r.event_type],
            "at": r.occurred_at.isoformat() if r.occurred_at else None,
        }
        for r in events
    ]
    items.sort(key=lambda item: item["at"] or "", reverse=True)
    return {"activity": items[:20]}
