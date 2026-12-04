from app.retrieval import evidence_capture as ec


def test_receipt_records_sort_and_window_of_outer_query():
    sql = ("select * from (select * from propai_sales where instance_date >= current_date - interval '12 months' "
           "order by price) s order by instance_date desc, id limit 8")
    with ec.capture_evidence() as receipts:
        ec.record_property_rows(sql, [{"price": 1}], ["JVC"])
    data = receipts[0]["data"]
    assert data["sorted_by"] == "instance_date desc, id"
    assert data["date_window"] == ["current_date - interval '12 months'"]


def test_receipt_records_where_clause_for_bound_filters():
    sql = "select * from propai_rents where area = %s and start >= %s and months = 12 group by 1"
    with ec.capture_evidence() as receipts:
        ec.record_property_rows(sql, [{"m": 1}], ["JLT", "2025-01-01"])
    assert receipts[0]["data"]["where"] == "area = %s and start >= %s and months = 12"
