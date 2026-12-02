"""Historical cup references scoped to a recipe, drum and prior roast days."""
from datetime import date

from fastapi import APIRouter, Depends
from psycopg.types.json import Jsonb

from core.access import allow
from core.db import transaction
from core.errors import DomainError
from domain.contracts import Machine, ReferenceIn, TraceIn
from domain.features import extract
from domain.rise_study import (
    LINEAGE_LEGACY_BACKFILL,
    LINEAGE_NEW_ORIGINAL,
    CurvePoint,
    CurveRecord,
)

router = APIRouter(prefix="/calibration", tags=["Historical calibration"])


def add_reference(conn, body: ReferenceIn, *, seed=False):
    policy = "ON CONFLICT DO NOTHING" if seed else ""
    measurements = extract(body)
    return conn.execute(f"""
        INSERT INTO calibration_roasts(
            reference_code,blend_code,roaster,roast_day,probe_file,cup_class,
            first_crack_seconds,drop_seconds,drop_celsius,development_percent,
            final_rise_celsius_per_min,mean_exhaust_celsius,points,curve_source
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'original') {policy}
        RETURNING reference_code,blend_code,roaster,roast_day,cup_class
        """, (body.reference_code, body.blend_code, body.roaster, body.roast_day, body.probe_file,
              body.cup_class.value, body.first_crack_seconds, *measurements.row(),
              Jsonb([point.model_dump() for point in body.points]))
    ).fetchone()


def prior_samples(conn, blend: str, roaster: str, day: date):
    return conn.execute("""
        SELECT * FROM calibration_roasts
        WHERE blend_code=%s AND roaster=%s AND roast_day<%s
        ORDER BY roast_day DESC,reference_code LIMIT 300
        """, (blend, roaster, day)).fetchall()


def load_study_records(conn) -> list[CurveRecord]:
    """Load every archived reference as a study curve record.

    Rows without a retained curve (pre-lineage archives) come back with an
    empty point tuple and are excluded by the study's both-methods-computable
    freeze gate rather than silently dropped.
    """
    rows = conn.execute("""
        SELECT reference_code,blend_code,roaster,roast_day,cup_class,
               first_crack_seconds,drop_seconds,development_percent,
               final_rise_celsius_per_min,points,curve_source,curve_received_at
        FROM calibration_roasts ORDER BY reference_code
        """).fetchall()
    records: list[CurveRecord] = []
    for row in rows:
        raw_points = row["points"] or []
        points = tuple(
            CurvePoint(
                seconds=int(point["seconds"]),
                bean_celsius=float(point["bean_celsius"]),
                exhaust_celsius=float(point.get("exhaust_celsius", 0.0)),
            )
            for point in raw_points
        )
        first_crack = row["first_crack_seconds"]
        if first_crack is None:
            # Recover the integer first-crack second from the stored ratio.
            first_crack = round(
                row["drop_seconds"] * (1.0 - row["development_percent"] / 100.0)
            )
        lineage = (LINEAGE_LEGACY_BACKFILL if row["curve_source"] == "backfilled"
                   else LINEAGE_NEW_ORIGINAL)
        records.append(CurveRecord(
            reference_code=row["reference_code"],
            blend_code=row["blend_code"],
            roaster=row["roaster"],
            roast_day=row["roast_day"],
            cup_class=row["cup_class"],
            first_crack_seconds=int(first_crack),
            points=points,
            received_at=row["curve_received_at"],
            lineage=lineage,
            legacy_final_rise=(float(row["final_rise_celsius_per_min"])
                                if lineage == LINEAGE_LEGACY_BACKFILL else None),
        ))
    return records


@router.post("/references", status_code=201)
def log_reference(body: ReferenceIn, _actor=Depends(allow("admin"))):
    with transaction() as conn:
        return add_reference(conn, body)


@router.post("/references/{reference_code}/curve", status_code=201)
def backfill_reference_curve(reference_code: str, body: TraceIn,
                            _actor=Depends(allow("admin"))):
    """Attach a later-supplied curve to a legacy reference.

    The backfilled curve is run through the original feature extraction so the
    old reference is converted back to the same five original features the
    daily model trains on.  A reference that already retains its original
    curve is immutable here.
    """
    with transaction() as conn:
        row = conn.execute(
            "SELECT reference_code, points FROM calibration_roasts "
            "WHERE reference_code=%s FOR UPDATE",
            (reference_code,),
        ).fetchone()
        if row is None:
            raise DomainError(404, "Calibration reference not found")
        if row["points"] is not None:
            raise DomainError(409, "This reference already retains its original curve")
        measurements = extract(body)
        return conn.execute("""
            UPDATE calibration_roasts SET
                first_crack_seconds=%s,
                points=%s,
                curve_source='backfilled',
                curve_received_at=now(),
                drop_seconds=%s,
                drop_celsius=%s,
                development_percent=%s,
                final_rise_celsius_per_min=%s,
                mean_exhaust_celsius=%s
            WHERE reference_code=%s
            RETURNING reference_code, curve_source, curve_received_at,
                      final_rise_celsius_per_min
            """, (body.first_crack_seconds,
                  Jsonb([point.model_dump() for point in body.points]),
                  *measurements.row(), reference_code)
        ).fetchone()


@router.get("/coverage")
def coverage(blend_code: str, roaster: Machine, _actor=Depends(allow())):
    with transaction() as conn:
        days = conn.execute("""
            SELECT roast_day,cup_class,count(*) AS observations
            FROM calibration_roasts WHERE blend_code=%s AND roaster=%s
            GROUP BY roast_day,cup_class ORDER BY roast_day DESC,cup_class
            """, (blend_code, roaster)).fetchall()
        return {"blend_code": blend_code, "roaster": roaster, "coverage": days}
