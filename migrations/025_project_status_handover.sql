-- Two fields of the project view, for projects Prop-AI lists without a DLD status. No stored record changes.
-- 1. Status: "Ready" from Prop-AI now counts as Completed. It was dropped, so the site said "Status not recorded".
--    These projects can then be claimed by agents and appear under Ready, like any other completed project.
-- 2. Handover: the filler date "Q2 2025" is hidden (most of these buildings had tenants renewing leases before it).
-- Undo: run the CREATE OR REPLACE VIEW statement from 023 again.
BEGIN;
SET LOCAL lock_timeout = '10s';
-- As in 023, except status_group and offplan_completion_year.
CREATE OR REPLACE VIEW public.propai_projects_dld AS
 SELECT r.row_key AS key,
    (r.payload ->> 'prop-ai_location_key_project'::text) AS location_key,
    (r.payload ->> 'project_id'::text) AS project_id,
    (r.payload ->> 'project_number'::text) AS project_number,
    COALESCE((r.payload ->> 'project_name_label'::text), (r.payload ->> 'project_name_en'::text)) AS name,
    COALESCE((r.payload ->> 'area_name_label'::text), (r.payload ->> 'area_name_en'::text)) AS area,
    COALESCE((r.payload ->> 'master_project_label'::text), (r.payload ->> 'master_project_en'::text)) AS master_project,
    COALESCE((r.payload ->> 'developer_name_en'::text), (r.payload ->> 'developer_name'::text), (st.payload ->> 'developer_name'::text)) AS developer,
    COALESCE(nullif(btrim(r.payload ->> 'developer_group'), ''), g.developer_group) AS developer_group,
    initcap(pp.segment) AS usage,
        CASE (r.payload ->> 'development_status'::text)
            WHEN 'FINISHED'::text THEN 'Completed'::text
            WHEN 'ACTIVE'::text THEN 'Under construction'::text
            WHEN 'PENDING'::text THEN 'Pending'::text
            WHEN 'NOT_STARTED'::text THEN 'Not started'::text
            WHEN 'CANCELLED'::text THEN 'Cancelled'::text
            WHEN 'FRIEZED'::text THEN 'Frozen'::text
            -- No DLD status: Prop-AI's own "Ready" (existing buildings DLD has no project record for).
            ELSE CASE WHEN (r.payload ->> 'development_status') IS NULL AND (r.payload ->> 'status_group') = 'Ready' THEN 'Completed'::text END
        END AS status_group,
    (r.payload ->> 'development_status'::text) AS development_status,
    (r.payload ->> 'offplan_status'::text) AS offplan_status,
    (r.payload ->> 'delivery_status'::text) AS delivery_status,
    (r.payload ->> 'data_status'::text) AS data_status,
    GREATEST((NULLIF((r.payload ->> 'percent_completed'::text), ''::text))::numeric, (NULLIF((st.payload ->> 'percent_completed'::text), ''::text))::numeric) AS percent_completed,
    COALESCE(((NULLIF((r.payload ->> 'project_start_date'::text), ''::text))::timestamp without time zone)::date, ((NULLIF((st.payload ->> 'project_start_date'::text), ''::text))::timestamp without time zone)::date) AS start_date,
    COALESCE(((NULLIF((r.payload ->> 'project_end_date'::text), ''::text))::timestamp without time zone)::date, ((NULLIF((st.payload ->> 'project_end_date'::text), ''::text))::timestamp without time zone)::date) AS end_date,
    ((NULLIF((r.payload ->> 'project_completion_date'::text), ''::text))::timestamp without time zone)::date AS completion_date,
    -- 'Q2 2025' is Prop-AI's filler when it has no date. Kept only when the project's own completion or end date is in that quarter.
        CASE WHEN (r.payload ->> 'offplan_completion_year') = 'Q2 2025'
              AND COALESCE(left(NULLIF(r.payload ->> 'project_completion_date', ''), 10), left(NULLIF(r.payload ->> 'project_end_date', ''), 10), left(NULLIF(st.payload ->> 'project_end_date', ''), 10), '') NOT BETWEEN '2025-04-01' AND '2025-06-30'
             THEN NULL::text
             ELSE (r.payload ->> 'offplan_completion_year'::text)
        END AS offplan_completion_year,
    (r.payload ->> 'propai_estimated_completion'::text) AS estimated_completion,
    (r.payload ->> 'project_description_en'::text) AS description,
    COALESCE((NULLIF((r.payload ->> 'latitude_prop_ai'::text), ''::text))::double precision, g.latitude) AS latitude,
    COALESCE((NULLIF((r.payload ->> 'longitude_prop_ai'::text), ''::text))::double precision, g.longitude) AS longitude,
    GREATEST((r.payload ->> 'last_inspection_date'::text), (st.payload ->> 'last_inspection_date'::text)) AS last_inspection_date,
        CASE
            WHEN ((st.payload ->> 'last_inspection_date'::text) > COALESCE((r.payload ->> 'last_inspection_date'::text), ''::text)) THEN (st.payload ->> 'latest_inspection_report_url'::text)
            ELSE (r.payload ->> 'inspection_report_url'::text)
        END AS inspection_report_url,
    jsonb_array_length(COALESCE((r.payload -> 'image_urls'::text), '[]'::jsonb)) AS image_count,
    (COALESCE((r.payload ->> 'project_name_label'::text), (r.payload ->> 'project_name_en'::text)) ~* '\mplot\M'::text) AS is_plot
   FROM ((propai_raw r
     LEFT JOIN propai_project_status st ON ((st.project_number = (r.payload ->> 'project_number'::text))))
     LEFT JOIN propai_project_prices pp ON ((pp.location_key = (r.payload ->> 'prop-ai_location_key_project'::text))))
     LEFT JOIN public.propai_project_gaps g ON g.key = r.row_key
  WHERE (r.dataset = 'projects'::text);
COMMIT;
