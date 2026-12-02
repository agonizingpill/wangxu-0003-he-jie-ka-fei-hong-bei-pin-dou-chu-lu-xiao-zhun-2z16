-- Rise-rate study lineage: new references retain their original curve;
-- legacy references may later receive a backfilled curve which is converted
-- back into the original five features by domain.features.extract.
ALTER TABLE calibration_roasts ADD COLUMN first_crack_seconds smallint;
ALTER TABLE calibration_roasts ADD COLUMN points jsonb CHECK (points IS NULL OR jsonb_typeof(points) = 'array');
ALTER TABLE calibration_roasts
    ADD COLUMN curve_source text NOT NULL DEFAULT 'original'
    CHECK (curve_source IN ('original', 'backfilled'));
ALTER TABLE calibration_roasts
    ADD COLUMN curve_received_at timestamptz NOT NULL DEFAULT now();
