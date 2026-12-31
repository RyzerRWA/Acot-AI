-- Preserve "(Phase N)" suffixes (e.g. International City (Phase 2), Dubai Health Care City (Phase 2))
-- when normalizing master_project names in propai_master_stats so projects, sales, and rents match the same key
-- while still stripping parenthetical abbreviations like (JVC) or repeating district names.
-- Apply manually on the database (not run automatically by the app); rebuilds propai_master_stats in place.
BEGIN;
SET LOCAL search_path = public;

DROP MATERIALIZED VIEW IF EXISTS public.propai_master_stats;
CREATE MATERIALIZED VIEW public.propai_master_stats AS
WITH s AS (
         SELECT upper(btrim(regexp_replace(regexp_replace(regexp_replace(propai_sales.master_project_prop_ai, '\(\s*(Phase\s*\d+)\s*\)'::text, ' \1'::text, 'gi'::text), '\s*\([^)]*\)'::text, ''::text, 'g'::text), '\s+'::text, ' '::text, 'g'::text))) AS k,
            (array_agg(propai_sales.master_project_prop_ai ORDER BY propai_sales.instance_date DESC))[1] AS name,
            count(*)::integer AS sales_total,
            count(*) FILTER (WHERE propai_sales.instance_date >= (CURRENT_DATE - '1 year'::interval))::integer AS sales_12m,
            percentile_cont(0.5::double precision) WITHIN GROUP (ORDER BY (propai_sales.sale_price::double precision)) FILTER (WHERE propai_sales.instance_date >= (CURRENT_DATE - '1 year'::interval)) AS median_price,
            percentile_cont(0.5::double precision) WITHIN GROUP (ORDER BY (propai_sales.price_per_sqft::double precision)) FILTER (WHERE propai_sales.instance_date >= (CURRENT_DATE - '1 year'::interval)) AS median_ppsf,
            max(propai_sales.instance_date) AS last_sale
           FROM propai_sales
          WHERE COALESCE(btrim(propai_sales.master_project_prop_ai), ''::text) <> ''::text AND propai_sales.deleted_at IS NULL AND COALESCE(propai_sales.outlier_flag, ''::text) <> 'True'::text AND propai_sales.instance_date <= CURRENT_DATE AND propai_sales.sale_price > 0::numeric
          GROUP BY (upper(btrim(regexp_replace(regexp_replace(regexp_replace(propai_sales.master_project_prop_ai, '\(\s*(Phase\s*\d+)\s*\)'::text, ' \1'::text, 'gi'::text), '\s*\([^)]*\)'::text, ''::text, 'g'::text), '\s+'::text, ' '::text, 'g'::text))))
        ), r AS (
         SELECT upper(btrim(regexp_replace(regexp_replace(regexp_replace(propai_rents.master_project_prop_ai, '\(\s*(Phase\s*\d+)\s*\)'::text, ' \1'::text, 'gi'::text), '\s*\([^)]*\)'::text, ''::text, 'g'::text), '\s+'::text, ' '::text, 'g'::text))) AS k,
            count(*)::integer AS rent_contracts,
            percentile_cont(0.5::double precision) WITHIN GROUP (ORDER BY (propai_rents.annual_amount::double precision)) AS median_rent
           FROM propai_rents
          WHERE COALESCE(btrim(propai_rents.master_project_prop_ai), ''::text) <> ''::text AND propai_rents.deleted_at IS NULL AND COALESCE(propai_rents.outlier_flag, ''::text) <> '1'::text AND propai_rents.contract_start_date >= (CURRENT_DATE - '1 year'::interval) AND propai_rents.contract_start_date <= CURRENT_DATE AND propai_rents.annual_amount > 0::numeric
          GROUP BY (upper(btrim(regexp_replace(regexp_replace(regexp_replace(propai_rents.master_project_prop_ai, '\(\s*(Phase\s*\d+)\s*\)'::text, ' \1'::text, 'gi'::text), '\s*\([^)]*\)'::text, ''::text, 'g'::text), '\s+'::text, ' '::text, 'g'::text))))
        ), p AS (
         SELECT upper(btrim(regexp_replace(regexp_replace(regexp_replace(propai_projects.master_project, '\(\s*(Phase\s*\d+)\s*\)'::text, ' \1'::text, 'gi'::text), '\s*\([^)]*\)'::text, ''::text, 'g'::text), '\s+'::text, ' '::text, 'g'::text))) AS k,
            count(*)::integer AS projects,
            (array_agg(btrim(regexp_replace(regexp_replace(regexp_replace(propai_projects.master_project, '\(\s*(Phase\s*\d+)\s*\)'::text, ' \1'::text, 'gi'::text), '\s*\([^)]*\)'::text, ''::text, 'g'::text), '\s+'::text, ' '::text, 'g'::text)) ORDER BY propai_projects.image_count DESC))[1] AS label
           FROM propai_projects
          WHERE NOT propai_projects.is_plot AND COALESCE(btrim(propai_projects.master_project), ''::text) <> ''::text
          GROUP BY (upper(btrim(regexp_replace(regexp_replace(regexp_replace(propai_projects.master_project, '\(\s*(Phase\s*\d+)\s*\)'::text, ' \1'::text, 'gi'::text), '\s*\([^)]*\)'::text, ''::text, 'g'::text), '\s+'::text, ' '::text, 'g'::text))))
        ), cv AS (
         SELECT DISTINCT ON ((upper(btrim(regexp_replace(regexp_replace(regexp_replace(p_1.master_project, '\(\s*(Phase\s*\d+)\s*\)'::text, ' \1'::text, 'gi'::text), '\s*\([^)]*\)'::text, ''::text, 'g'::text), '\s+'::text, ' '::text, 'g'::text))))) upper(btrim(regexp_replace(regexp_replace(regexp_replace(p_1.master_project, '\(\s*(Phase\s*\d+)\s*\)'::text, ' \1'::text, 'gi'::text), '\s*\([^)]*\)'::text, ''::text, 'g'::text), '\s+'::text, ' '::text, 'g'::text))) AS k,
            i.object_name AS cover_object
           FROM propai_projects p_1
             JOIN propai_project_images i ON i.project_key = p_1.key
          WHERE NOT p_1.is_plot AND COALESCE(btrim(p_1.master_project), ''::text) <> ''::text
          ORDER BY (upper(btrim(regexp_replace(regexp_replace(regexp_replace(p_1.master_project, '\(\s*(Phase\s*\d+)\s*\)'::text, ' \1'::text, 'gi'::text), '\s*\([^)]*\)'::text, ''::text, 'g'::text), '\s+'::text, ' '::text, 'g'::text)))), p_1.image_count DESC, i."position"
        )
 SELECT s.k,
    COALESCE(p.label, initcap(lower(s.name))) AS name,
    COALESCE(p.projects, 0) AS projects,
    s.sales_total,
    s.sales_12m,
    s.median_price,
    s.median_ppsf,
    s.last_sale,
    COALESCE(r.rent_contracts, 0) AS rent_contracts,
    r.median_rent,
    cv.cover_object
   FROM s
     LEFT JOIN r ON r.k = s.k
     LEFT JOIN p ON p.k = s.k
     LEFT JOIN cv ON cv.k = s.k;
CREATE UNIQUE INDEX propai_master_stats_k ON public.propai_master_stats USING btree (k);

COMMIT;
