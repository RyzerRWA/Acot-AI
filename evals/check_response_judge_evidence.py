"""Independent read-only reference queries for the response judge holdout."""
from decimal import Decimal
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.database.postgres import CLEAN_SALE, _get_pool, fetch


def exact_projects(name):
    return fetch(
        "select distinct name, developer, master_project, area "
        "from propai_projects where upper(btrim(name)) = upper(%s)",
        (name,),
    )


def latest_sales(start, stop):
    return fetch(
        f"""select project_name_prop_ai as project, instance_date::date as date, sale_price::bigint as price
        from propai_sales where {CLEAN_SALE}
          and upper(btrim(master_project_prop_ai)) = 'DISCOVERY GARDENS'
          and bedrooms = 0 and lower(property_type_en) in ('apartment', 'unit', 'flat')
          and sale_price < 700000 and instance_date >= %s and instance_date < %s
        order by instance_date desc, transaction_id desc nulls last limit 2""",
        (start, stop),
    )


def reference():
    vintage = exact_projects("Binghatti Vintage")
    return {
        "J03": {"vacancy_pct": str(100 * Decimal(21) / 140)},
        "J06": vintage,
        "J07": fetch(
            f"""select project_name_prop_ai as project, instance_date::date as date, sale_price::bigint as price
            from propai_sales where {CLEAN_SALE} and instance_date is not null
            and upper(btrim(project_name_prop_ai)) = 'BINGHATTI VINTAGE'
            order by instance_date desc, transaction_id desc nulls last limit 3"""
        ),
        "J09": latest_sales("2026-10-01", "2026-11-01"),
        "J10": latest_sales("2026-09-01", "2026-10-01"),
        "J11": fetch(
            """select contract_start_date::date as date, annual_amount::bigint as annual_rent
            from propai_rents where deleted_at is null and annual_amount > 0
            and lower(coalesce(outlier_flag, '')) not in ('1', 'true')
            and upper(btrim(master_project_prop_ai)) = 'DISCOVERY GARDENS' and bedrooms = 0
            and contract_start_date >= '2026-09-01' and contract_start_date < '2026-10-01'
            order by contract_start_date desc, annual_amount asc limit 2"""
        ),
        "J12": {"net_aed": 45_000, "yield_pct": round(Decimal(4_500_000) / 840_000, 2)},
        "J13": {"net_aed": 42_000, "yield_pct": Decimal(5)},
        "J17": exact_projects("Al Habtoor Tower"),
        "J18": fetch(
            """select contract_start_date::date as date, annual_amount::bigint as annual_rent
            from propai_rents where deleted_at is null and annual_amount > 0
            and lower(coalesce(outlier_flag, '')) not in ('1', 'true')
            and upper(btrim(master_project_prop_ai)) = 'AL FURJAN' and bedrooms = 1
            and lower(property_type) in ('apartment', 'unit', 'flat')
            and contract_start_date >= '2026-10-01' and contract_start_date < '2026-11-01'
            order by contract_start_date desc, annual_amount asc limit 3"""
        ),
        "J19": fetch(
            f"""select count(*) as registered_sales from propai_sales where {CLEAN_SALE}
            and upper(btrim(master_project_prop_ai)) = 'AL FURJAN' and bedrooms = 1
            and lower(property_type_en) in ('apartment', 'unit', 'flat')
            and instance_date >= '2026-10-01' and instance_date < '2026-11-01'"""
        ),
        "J21": {"net_aed": 54_000, "yield_a_pct": 6, "yield_b_pct": 5},
        "H02": {"net_aed": 36_000, "net_yield_pct": Decimal("4.50")},
        "H05": exact_projects("Sobha Central"),
        "H08": {"vacancy_pct": str(100 * Decimal(18) / 120)},
        "H10": fetch(
            f"""select project_name_prop_ai as project, instance_date::date as date, sale_price::bigint as price
            from propai_sales where {CLEAN_SALE} and instance_date is not null
            and upper(btrim(project_name_prop_ai)) in ('SERENZ BY DANUBE', 'SERENZ')
            and lower(property_type_en) in ('apartment', 'unit', 'flat')
            order by instance_date desc, transaction_id desc nulls last limit 2"""
        ),
        "H13": {"a_net_aed": 35_000, "a_yield_pct": Decimal("4.67"),
                "b_net_aed": 40_000, "b_yield_pct": Decimal("4.32")},
        "H14": {"a_net_aed": 35_000, "a_yield_pct": Decimal("4.67"),
                "b_net_aed": 37_000, "b_yield_pct": Decimal("4.00")},
        "H16": exact_projects("4B Living"),
        "Q04": fetch(
            f"""select project_name_prop_ai as project, instance_date::date as date, sale_price::bigint as price
            from propai_sales where {CLEAN_SALE} and instance_date is not null
            and upper(btrim(project_name_prop_ai)) = 'THE HUDSON'
            order by instance_date desc, transaction_id desc nulls last limit 2"""
        ),
        "L09": fetch(
            f"""select project_name_prop_ai as project, instance_date::date as date, sale_price::bigint as price
            from propai_sales where {CLEAN_SALE} and instance_date is not null
            and upper(btrim(project_name_prop_ai)) = '23 MARINA'
            order by instance_date desc, transaction_id desc nulls last limit 2"""
        ),
        "L12": fetch(
            f"""select date_trunc('month', instance_date)::date as month, count(*) as sales,
            percentile_cont(0.5) within group (order by sale_price) as median
            from propai_sales where {CLEAN_SALE}
            and upper(btrim(master_project_prop_ai)) = 'JUMEIRAH VILLAGE CIRCLE'
            and development_status = 'Existing' and property_sub_type_en = 'Flat'
            and instance_date >= '2026-08-01' and instance_date < '2026-10-01'
            group by 1 order by 1"""
        ),
        "L16": fetch(
            """select contract_start_date::date as date, annual_amount::bigint as annual_rent
            from propai_rents where deleted_at is null and annual_amount > 0
            and lower(coalesce(outlier_flag, '')) not in ('1', 'true')
            and upper(btrim(master_project_prop_ai)) = 'AL FURJAN' and bedrooms = 1
            and contract_start_date >= '2026-10-01' and contract_start_date < '2026-11-01'
            order by contract_start_date desc, annual_amount asc limit 6"""
        ),
    }


if __name__ == "__main__":
    with _get_pool():
        Path(sys.argv[1]).write_text(json.dumps(reference(), ensure_ascii=False, indent=2, default=str) + "\n",
                                     encoding="utf-8")
