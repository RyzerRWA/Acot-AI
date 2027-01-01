-- Projects without a Prop-AI id were keyed by a hash of the whole record, image links included, so refreshes saved them again.
-- Keeps one record per DLD project number, with the newest data; its photos move with it. Run on BOTH databases (acotdb and
-- acot_market), after a backup of the hash-keyed rows. scripts/propai_sync.py no longer makes these copies.
BEGIN;
SET LOCAL lock_timeout = '10s';
DO $$ BEGIN
  IF NOT pg_try_advisory_xact_lock(7201126) THEN RAISE EXCEPTION 'a market refresh is running, try again later'; END IF;
END $$;
-- Keys that a claim, chat, lead or saved project in acotdb points at (2026-12-31). They stay.
CREATE TEMP TABLE pinned ON COMMIT DROP AS SELECT * FROM (VALUES ('2db65ec11e03e5e526d9296c843160f48a7de8c9'),('4fa882e4afe37059659fd0e4365f79b88378c0af'),('73fa7675e9c7e59b34c4ccfd57e71bb2664409ca')) v(key);
CREATE TEMP TABLE same_project ON COMMIT DROP AS
WITH r AS (
  SELECT row_key AS key, payload->>'project_number' AS num, fetched_at, row_key IN (SELECT key FROM pinned) AS pin
  FROM public.propai_raw WHERE dataset = 'projects' AND row_key ~ '^[0-9a-f]{40}$' AND coalesce(payload->>'project_number', '') <> ''
)
SELECT key, num, pin, first_value(key) OVER (PARTITION BY num ORDER BY pin DESC, fetched_at DESC, key) AS keep,
       first_value(key) OVER (PARTITION BY num ORDER BY fetched_at DESC, key) AS newest
FROM r;
UPDATE public.propai_raw k SET payload = n.payload, fetched_at = n.fetched_at
FROM same_project s JOIN public.propai_raw n ON n.dataset = 'projects' AND n.row_key = s.newest
WHERE k.dataset = 'projects' AND k.row_key = s.key AND (s.key = s.keep OR s.pin) AND s.key <> s.newest;
-- Photos: from a copy, or saved under a key no record has (matched to the project by picture).
CREATE TEMP TABLE photo_move ON COMMIT DROP AS
SELECT DISTINCT ON (keep) keep, key FROM (
  SELECT s.keep, s.key, 0 AS rank FROM same_project s WHERE s.key <> s.keep
  UNION ALL
  SELECT s.keep, v.key, v.rank FROM (VALUES ('32c38d8dd8a91d86872c167c39a0ddf110ee0ff6', '4530', 1), ('96a8d9f702ff849fc0b2d7e5b428dbd128fa8cbc', '4530', 2), ('40cb82add7413e4b354a56cb0b25384fde945d00', '4429', 1), ('ce47fe5fd6cda86c1d33fcc7203b44e4ec74c60e', '4314', 1), ('002f254883d9de9bff05e3df44509f64f3333b0f', '1166', 1)) v(key, num, rank)
  JOIN same_project s ON s.num = v.num AND s.key = s.keep
) m
WHERE EXISTS (SELECT 1 FROM public.propai_project_images i WHERE i.project_key = m.key)
  AND NOT EXISTS (SELECT 1 FROM public.propai_project_images i WHERE i.project_key = m.keep)
ORDER BY keep, (SELECT count(*) FROM public.propai_project_images i WHERE i.project_key = m.key) DESC, rank, key; -- the fullest set
UPDATE public.propai_project_images i SET project_key = m.keep FROM photo_move m WHERE i.project_key = m.key;
DELETE FROM public.propai_project_gaps g USING same_project s WHERE g.key = s.key AND s.key <> s.keep AND NOT s.pin
  AND EXISTS (SELECT 1 FROM public.propai_project_gaps k WHERE k.key = s.keep);
UPDATE public.propai_project_gaps g SET key = s.keep FROM same_project s WHERE g.key = s.key AND s.key <> s.keep AND NOT s.pin;
DELETE FROM public.propai_raw r USING same_project s WHERE r.dataset = 'projects' AND r.row_key = s.key AND s.key <> s.keep AND NOT s.pin;
COMMIT;
