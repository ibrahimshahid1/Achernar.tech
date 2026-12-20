-- Preserve the exact committed acknowledgement for retries across restarts.
ALTER TABLE capture_attempts ADD COLUMN result_json TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS capture_request_active
    ON capture_attempts(rig_id, json_extract(requested_json, '$.client_request_id'))
    WHERE status IN ('started', 'committed');
