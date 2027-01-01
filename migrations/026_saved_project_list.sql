-- The project view unpacks JSON on every read (about 2 seconds), and every projects page and search waited for it.
-- This saves its result and points propai_projects at the saved copy. Same columns, same rows; no stored record changes.
-- app/market_refresh.py refreshes it. After loading project data by hand:
--   REFRESH MATERIALIZED VIEW CONCURRENTLY public.propai_projects_saved;
-- Run on acot_market. Undo: run the CREATE OR REPLACE VIEW public.propai_projects statement from 021, then
--   DROP MATERIALIZED VIEW public.propai_projects_saved;
BEGIN;
SET LOCAL lock_timeout = '10s';
DO $$ BEGIN
  IF NOT pg_try_advisory_xact_lock(7201126) THEN RAISE EXCEPTION 'a market refresh is running, try again later'; END IF;
END $$;
DO $$
DECLARE body text := pg_get_viewdef('public.propai_projects'::regclass); cols text;
BEGIN
  IF to_regclass('public.propai_projects_saved') IS NOT NULL THEN RAISE EXCEPTION 'already applied'; END IF;
  EXECUTE 'CREATE MATERIALIZED VIEW public.propai_projects_saved AS ' || body;
  SELECT string_agg(quote_ident(attname), ', ' ORDER BY attnum) INTO cols
    FROM pg_attribute WHERE attrelid = 'public.propai_projects'::regclass AND attnum > 0 AND NOT attisdropped;
  EXECUTE 'CREATE OR REPLACE VIEW public.propai_projects AS SELECT ' || cols || ' FROM public.propai_projects_saved';
END $$;
CREATE UNIQUE INDEX propai_projects_saved_key ON public.propai_projects_saved(key);
CREATE INDEX propai_projects_saved_location_key ON public.propai_projects_saved(location_key);
COMMIT;
-- Outside the transaction so the site is not kept waiting.
ANALYZE public.propai_projects_saved;
