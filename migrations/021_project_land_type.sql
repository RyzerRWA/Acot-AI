-- 1. A building is not Land because its developer bought the plot (Al Ezz Tower, Renascent Tower): only plot entries are Land now.
-- 2. Progress and last inspection take the further-along / later of Prop-AI's two feeds, because either one can lag (Skyflame 1: 15% and 0%).
-- Same columns as migration 015; only main_type, types and segment change in the prices view. The new view is built beside the live one and
-- swapped in at the end, so the site keeps reading the old one meanwhile. Do not run during a market refresh.
DROP MATERIALIZED VIEW IF EXISTS public.propai_project_prices_new;
CREATE MATERIALIZED VIEW public.propai_project_prices_new AS
WITH pn AS (
  SELECT DISTINCT ON (payload ->> 'project_number') payload ->> 'project_number' AS num, payload ->> 'prop-ai_location_key_project' AS lk
  FROM public.propai_raw
  WHERE dataset = 'projects' AND coalesce(payload ->> 'project_number', '') <> '' AND payload ->> 'prop-ai_location_key_project' IS NOT NULL
  ORDER BY payload ->> 'project_number', (coalesce(payload ->> 'project_name_en', '') ~* '\mplot\M')),
sl AS (
  SELECT coalesce(s.location_key_project, pn.lk) AS k, s.property_type, s.sale_price, s.price_per_sqft, s.instance_date, s.outlier_flag
  FROM public.propai_sales s LEFT JOIN pn ON pn.num = s.project_number WHERE s.deleted_at IS NULL),
rl AS (
  SELECT coalesce(r.location_key_project, pn.lk) AS k, r.property_type, r.contract_start_date
  FROM public.propai_rents r LEFT JOIN pn ON pn.num = r.project_number WHERE r.deleted_at IS NULL),
t AS (
  SELECT k, property_type AS type FROM sl WHERE k IS NOT NULL
  UNION ALL
  SELECT k, property_type FROM rl WHERE k IS NOT NULL
), n AS (SELECT k, type, count(*) c FROM t WHERE type IS NOT NULL AND type <> 'Other' GROUP BY 1, 2),
pu AS (
  SELECT payload ->> 'prop-ai_location_key_project' AS k, max(payload ->> 'project_usage') AS project_usage,
         bool_and(coalesce(payload ->> 'project_name_label', payload ->> 'project_name_en', '') ~* '\mplot\M') AS is_plot
  FROM public.propai_raw WHERE dataset = 'projects' GROUP BY 1),
-- "Land" counts only for plot entries: for a building it is the developer buying the site.
nl AS (SELECT n.*, pu.project_usage, (n.type <> 'Land' OR coalesce(pu.is_plot, false)) AS own FROM n LEFT JOIN pu ON pu.k = n.k),
seg AS (
  SELECT k, (array_agg(type ORDER BY c DESC) FILTER (WHERE own))[1] AS main_type, (array_agg(type ORDER BY c DESC) FILTER (WHERE own))[1:3] AS types,
         CASE WHEN bool_or(own) THEN
           (array_agg(CASE WHEN type IN ('Apartment','Villa','Hotel Apartment','Stacked Townhouse','Stacked Townhouses') THEN 'residential'
                           WHEN type = 'Office' THEN 'office' WHEN type IN ('Shop','Showroom','Warehouse','Building') THEN 'commercial'
                           WHEN type = 'Land' THEN 'land' END ORDER BY c DESC) FILTER (WHERE own))[1]
         -- no unit sold yet: the project's registered use
         WHEN max(project_usage) ~* 'residential|mixed' THEN 'residential'
         WHEN max(project_usage) ~* 'commercial|industrial' THEN 'commercial' END AS segment
  FROM nl GROUP BY k),
r AS (SELECT k, count(*)::int AS rent_contracts FROM rl WHERE k IS NOT NULL AND contract_start_date <= current_date GROUP BY 1),
p AS (
  SELECT k, count(*)::int AS sales_count, avg(sale_price)::float8 AS avg_price, avg(price_per_sqft)::float8 AS avg_price_per_sqft,
         count(*) FILTER (WHERE instance_date >= current_date - interval '12 months')::int AS sales_12m,
         count(*) FILTER (WHERE instance_date < current_date - interval '12 months')::int AS sales_prev12m,
         (percentile_cont(0.5) WITHIN GROUP (ORDER BY sale_price) FILTER (WHERE instance_date >= current_date - interval '12 months'))::float8 AS median_price_12m,
         (percentile_cont(0.5) WITHIN GROUP (ORDER BY price_per_sqft) FILTER (WHERE instance_date >= current_date - interval '12 months'))::float8 AS median_ppsf_12m
  FROM sl
  WHERE k IS NOT NULL AND instance_date >= current_date - interval '24 months' AND instance_date <= current_date AND sale_price > 0
        AND coalesce(outlier_flag,'') <> 'True'
  GROUP BY 1)
SELECT coalesce(seg.k, p.k) AS location_key, p.sales_count, p.avg_price, p.avg_price_per_sqft, p.sales_12m, p.sales_prev12m, p.median_price_12m, p.median_ppsf_12m, seg.main_type, seg.types, seg.segment, coalesce(r.rent_contracts, 0) AS rent_contracts
FROM seg FULL JOIN p ON p.k = seg.k LEFT JOIN r ON r.k = coalesce(seg.k, p.k);
CREATE UNIQUE INDEX propai_project_prices_new_key ON public.propai_project_prices_new(location_key);
ANALYZE public.propai_project_prices_new;

BEGIN;
SET LOCAL lock_timeout = '10s';
ALTER MATERIALIZED VIEW public.propai_project_prices RENAME TO propai_project_prices_old;
ALTER INDEX public.propai_project_prices_key RENAME TO propai_project_prices_old_key;
ALTER MATERIALIZED VIEW public.propai_project_prices_new RENAME TO propai_project_prices;
ALTER INDEX public.propai_project_prices_new_key RENAME TO propai_project_prices_key;

-- As in migration 015 except percent_completed, last_inspection_date and inspection_report_url. A view stays tied to the table it was created on, so both are pointed at the new one.
CREATE OR REPLACE VIEW public.propai_projects_dld AS
SELECT r.row_key AS key,
       r.payload->>'prop-ai_location_key_project'      AS location_key,
       r.payload->>'project_id'                        AS project_id,
       r.payload->>'project_number'                    AS project_number,
       coalesce(r.payload->>'project_name_label', r.payload->>'project_name_en') AS name,
       coalesce(r.payload->>'area_name_label', r.payload->>'area_name_en')       AS area,
       coalesce(r.payload->>'master_project_label', r.payload->>'master_project_en') AS master_project,
       coalesce(r.payload->>'developer_name_en', r.payload->>'developer_name', st.payload->>'developer_name')   AS developer,
       r.payload->>'developer_group'                   AS developer_group,
       initcap(pp.segment)                           AS usage,
       CASE r.payload->>'development_status' WHEN 'FINISHED' THEN 'Completed' WHEN 'ACTIVE' THEN 'Under construction' WHEN 'PENDING' THEN 'Pending'
            WHEN 'NOT_STARTED' THEN 'Not started' WHEN 'CANCELLED' THEN 'Cancelled' WHEN 'FRIEZED' THEN 'Frozen' ELSE NULL END AS status_group,
       r.payload->>'development_status'                AS development_status,
       r.payload->>'offplan_status'                    AS offplan_status,
       r.payload->>'delivery_status'                   AS delivery_status,
       r.payload->>'data_status'                       AS data_status,
       greatest(nullif(r.payload->>'percent_completed','')::numeric, nullif(st.payload->>'percent_completed','')::numeric) AS percent_completed,
       coalesce(nullif(r.payload->>'project_start_date','')::timestamp::date, nullif(st.payload->>'project_start_date','')::timestamp::date) AS start_date,
       coalesce(nullif(r.payload->>'project_end_date','')::timestamp::date, nullif(st.payload->>'project_end_date','')::timestamp::date) AS end_date,
       nullif(r.payload->>'project_completion_date','')::timestamp::date AS completion_date,
       r.payload->>'offplan_completion_year'           AS offplan_completion_year,
       r.payload->>'propai_estimated_completion'       AS estimated_completion,
       r.payload->>'project_description_en'            AS description,
       nullif(r.payload->>'latitude_prop_ai','')::float8  AS latitude,
       nullif(r.payload->>'longitude_prop_ai','')::float8 AS longitude,
       greatest(r.payload->>'last_inspection_date', st.payload->>'last_inspection_date') AS last_inspection_date,
       CASE WHEN st.payload->>'last_inspection_date' > coalesce(r.payload->>'last_inspection_date', '') THEN st.payload->>'latest_inspection_report_url'
            ELSE r.payload->>'inspection_report_url' END AS inspection_report_url,
       jsonb_array_length(coalesce(r.payload->'image_urls', '[]'::jsonb)) AS image_count,
       -- individual plot entries (e.g. 'Qpoint Liwan (Plot R093)') are not main projects; lists hide them
       (coalesce(r.payload->>'project_name_label', r.payload->>'project_name_en') ~* '\mplot\M') AS is_plot
FROM public.propai_raw r
LEFT JOIN public.propai_project_status st ON st.project_number = r.payload->>'project_number'
LEFT JOIN public.propai_project_prices pp ON pp.location_key = r.payload->>'prop-ai_location_key_project'
WHERE r.dataset = 'projects';

CREATE OR REPLACE VIEW public.propai_projects AS
SELECT * FROM public.propai_projects_dld
UNION ALL
SELECT d.k, d.k, NULL::text, NULL::text, d.name, d.area, d.master_project, NULL::text, d.developer_group, initcap(pp.segment),
       CASE WHEN d.offplan THEN 'Under construction' ELSE 'Completed' END, NULL::text, NULL::text, NULL::text, NULL::text,
       NULL::numeric, NULL::date, NULL::date, NULL::date, NULL::text, NULL::text, NULL::text, NULL::double precision, NULL::double precision,
       NULL::text, NULL::text, 0, false
FROM public.propai_derived_projects d LEFT JOIN public.propai_project_prices pp ON pp.location_key = d.k;

DROP MATERIALIZED VIEW public.propai_project_prices_old;
COMMIT;
